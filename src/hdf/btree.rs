use super::helpers::invalid_data;
pub(crate) use super::{
    data_object::{DataLayout, DataSpace},
    helpers::varint_size,
    parser::Input,
};

use std::borrow::Cow;
use std::collections::HashSet;

use miniz_oxide::inflate::decompress_to_vec_zlib_with_limit;
use winnow::ModalResult;
use winnow::Parser;
use winnow::binary::{le_u8, le_u16, le_u32, le_u64};
use winnow::combinator::repeat;
use winnow::error::StrContext;
use winnow::stream::Stream;
use winnow::token::{literal, take};

use log::info;

/// ASCII C format:                 [   T,    R,    E,    E]
pub const TREE_SIGNATURE: [u8; 4] = [0x54, 0x52, 0x45, 0x45];

/// Supported filters actually applied to one chunk.
struct ChunkEncoding {
    shuffled: bool,
    deflated: bool,
    checksummed: bool,
}

impl ChunkEncoding {
    /// Recognize optional shuffle, deflate, and Fletcher32 in write order, skipping masked filters.
    fn from_pipeline(pipeline: &[u16], mask: u32) -> Option<Self> {
        const DEFLATE: u16 = 1;
        const SHUFFLE: u16 = 2;
        const FLETCHER32: u16 = 3;

        let mut active = pipeline
            .iter()
            .enumerate()
            .filter_map(|(index, &id)| (mask & (1 << index) == 0).then_some(id))
            .peekable();

        let shuffled = active.next_if_eq(&SHUFFLE).is_some();
        let deflated = active.next_if_eq(&DEFLATE).is_some();
        let checksummed = active.next_if_eq(&FLETCHER32).is_some();

        active.next().is_none().then_some(Self {
            shuffled,
            deflated,
            checksummed,
        })
    }
}

/// Verify and strip the Fletcher32 trailer. HDF5 sums big-endian words,
/// padding an odd final byte with a zero low byte.
fn verify_fletcher32(chunk: &[u8]) -> ModalResult<&[u8]> {
    let (data, trailer) = chunk
        .split_last_chunk::<4>()
        .ok_or_else(|| invalid_data("truncated Fletcher32 checksum"))?;
    let fold = |sum: u32| (sum & 0xffff) + (sum >> 16);
    let mut sum1 = 0;
    let mut sum2 = 0;

    for pair in data.chunks(2) {
        let word = u16::from_be_bytes([pair[0], pair.get(1).copied().unwrap_or(0)]);
        sum1 = fold(sum1 + u32::from(word));
        sum2 = fold(sum2 + sum1);
    }

    let expected = ((sum2 << 16) | sum1).to_le_bytes();
    let [a, b, c, d] = *trailer;

    // Older HDF5 writers swapped the bytes within each 16-bit sum.
    if expected != *trailer && expected != [b, a, d, c] {
        return Err(invalid_data("Fletcher32 checksum mismatch"));
    }

    Ok(data)
}

/// Header of a v1 raw-data chunk index node. Only level zero points to chunks.
struct ChunkNode {
    level: u8,
    entries: u16,
}

impl ChunkNode {
    /// Read the node header and leave the cursor at its first key.
    fn read(input: &mut Input) -> ModalResult<Self> {
        literal(TREE_SIGNATURE).parse_next(input)?;
        le_u8
            .verify(|&kind| kind == 1)
            .context(StrContext::Label("raw-data chunk B-tree node type"))
            .parse_next(input)?;

        let level = le_u8.parse_next(input)?;
        let entries = le_u16
            .verify(|e| *e <= 0x1000)
            .context(StrContext::Label("Tree entries used"))
            .context(StrContext::Expected("<= 0x1000".into()))
            .parse_next(input)?;

        // The parent indexes every child; there is no need to follow sibling links.
        take(2 * usize::from(input.state.size_of_offsets())).parse_next(input)?;

        Ok(Self { level, entries })
    }

    /// Walk child pointers iteratively, visiting each leaf's records once.
    /// Internal keys delimit subtrees; their sizes and filter masks are not chunk metadata.
    fn visit_leaves(
        mut self,
        input: &mut Input,
        rank: usize,
        mut visit: impl FnMut(&mut Input, u16) -> ModalResult<()>,
    ) -> ModalResult<()> {
        let key_size = 2 * size_of::<u32>() + (rank + 1) * size_of::<u64>();
        let mut pending = Vec::new();
        let mut seen = HashSet::new();

        loop {
            if self.level == 0 {
                visit(input, self.entries)?;
            } else {
                for _ in 0..self.entries {
                    take(key_size).parse_next(input)?;
                    let addr = child_address
                        .verify(|addr| seen.insert(*addr))
                        .context(StrContext::Label("repeated chunk-index node"))
                        .parse_next(input)?;

                    pending.push((addr, self.level - 1));
                }
            }

            let Some((address, expected_level)) = pending.pop() else {
                return Ok(());
            };

            input.input.reset_to_start();
            take(address).parse_next(input)?;

            self = Self::read
                .verify(|node| node.level == expected_level)
                .context(StrContext::Label("chunk-index child level"))
                .parse_next(input)?;
        }
    }
}

/// Read a chunk or subtree address within this file.
fn child_address(input: &mut Input) -> ModalResult<usize> {
    let valid = 1..input.state.end_of_file_address();

    varint_size(input.state.size_of_offsets())
        .verify(|address| valid.contains(address))
        .try_map(usize::try_from)
        .context(StrContext::Label("chunk-index child address"))
        .parse_next(input)
}

/// Read indexed chunks, undoing their active filters and placing in-bounds
/// elements at their dataspace coordinates.
pub(crate) fn tree(
    data_space: &DataSpace,
    data_layout: &DataLayout,
    filters: &[u16],
) -> impl FnMut(&mut Input) -> ModalResult<Vec<u8>> {
    move |input| {
        let dimensionality = data_space.dimensionality as usize;

        if dimensionality > 3 {
            return Err(invalid_data("chunk index dimensionality"));
        }

        let root = ChunkNode::read(input)?;
        let elements = data_layout
            .iter()
            .take(dimensionality)
            .fold(1, |acc, x| u32::saturating_mul(acc, *x));

        let size = data_layout
            .get(dimensionality)
            .copied()
            .ok_or_else(|| invalid_data("chunk element size"))?;

        info!("Tree elements: {elements}, size: {size}");

        if elements == 0 || size == 0 || elements >= 0x130000 || size > 0x10 {
            return Err(invalid_data("chunk element count or size"));
        }

        let data_len = data_space
            .dimension_size
            .iter()
            .fold(u64::from(size), |n, &dim| n.saturating_mul(dim));

        if data_len > 0x1000_0000 {
            return Err(invalid_data("chunked dataset byte length"));
        }

        let mut data = vec![0; data_len as usize];

        root.visit_leaves(input, dimensionality, |input, entries| {
            // The trailing boundary key has no child chunk or filters to decode.
            for _ in 0..entries {
                let size_of_chunk = le_u32.parse_next(input)?;
                let encoding = le_u32
                    .verify_map(|mask| ChunkEncoding::from_pipeline(filters, mask))
                    .context(StrContext::Label("unsupported TREE chunk filters"))
                    .parse_next(input)?;

                let start: Vec<u64> = repeat(dimensionality, le_u64).parse_next(input)?;
                info!("start {start:#?}");

                le_u64
                    .verify(|&offset| offset == 0)
                    .context(StrContext::Label("chunk byte offset within element"))
                    .parse_next(input)?;

                let child_pointer = child_address(input)?;
                info!(" data at {child_pointer:#x} len {size_of_chunk}");

                let cp = input.checkpoint();
                input.input.reset_to_start();

                let _skip = take(child_pointer).parse_next(input)?;
                let chunk = take(size_of_chunk).parse_next(input)?;
                let chunk = if encoding.checksummed {
                    verify_fletcher32(chunk)?
                } else {
                    chunk
                };
                let olen = (elements * size) as usize;

                let output = if encoding.deflated {
                    let inflated = decompress_to_vec_zlib_with_limit(chunk, olen)
                        .map_err(|_| invalid_data("deflated chunk data"))?;
                    Cow::Owned(inflated)
                } else {
                    Cow::Borrowed(chunk)
                };

                if output.len() != olen {
                    return Err(invalid_data("decoded chunk length"));
                }

                // Safe array access with defaults
                let dy = data_layout.get(1).copied().unwrap_or(1) as u64;
                let dz = data_layout.get(2).copied().unwrap_or(1) as u64;
                let sx = data_space.dimension_size.first().copied().unwrap_or(1);
                let sy = data_space.dimension_size.get(1).copied().unwrap_or(1);
                let sz = data_space.dimension_size.get(2).copied().unwrap_or(1);
                let dzy = dz * dy;
                let szy = sz * sy;

                let olen = olen as u64;
                let size = size as u64;
                let elements = elements as u64;

                let element_and_byte = |i| {
                    if encoding.shuffled {
                        (i % elements, i / elements)
                    } else {
                        (i / size, i % size)
                    }
                };

                match dimensionality {
                    1 => {
                        for i in 0..olen {
                            let (element, b) = element_and_byte(i);
                            let x = element + start[0];

                            if x < sx {
                                let j = x * size + b;
                                if j < data_len {
                                    data[j as usize] = output[i as usize];
                                }
                            }
                        }
                    }
                    2 => {
                        for i in 0..olen {
                            let (mut x, b) = element_and_byte(i);
                            let y = x % dy + start[1];
                            x = x / dy + start[0];

                            if y < sy && x < sx {
                                let j = ((x * sy + y) * size) + b;
                                if j < data_len {
                                    data[j as usize] = output[i as usize];
                                }
                            }
                        }
                    }
                    3 => {
                        for i in 0..olen {
                            let (mut x, b) = element_and_byte(i);
                            let z = x % dz + start[2];
                            let y = (x / dz) % dy + start[1];
                            x = (x / dzy) + start[0];

                            if z < sz && y < sy && x < sx {
                                let j = (x * szy + y * sz + z) * size + b;
                                if j < data_len {
                                    data[j as usize] = output[i as usize];
                                }
                            }
                        }
                    }
                    _ => {
                        return Err(invalid_data("chunk index dimensionality"));
                    }
                }

                input.reset(&cp);
            }

            Ok(())
        })?;

        Ok(data)
    }
}
