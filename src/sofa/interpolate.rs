//! Filter interpolation using inverse distance weighting.
//!
//! Combines the nearest measurement with up to 6 directional neighbors
//! using inverse distance weighting for smooth HRTF interpolation.

use arrayvec::ArrayVec;

use crate::filter::Filter;

use super::kdtree::Point3;
use super::neighbors::Neighborhood;
use super::reader::Hrtf;

/// Write interpolated taps into `filter` and return the per-ear delays in samples.
///
/// Copy exact matches directly. Otherwise blend the nearest measurement and
/// its directional neighbors using normalized inverse-distance weights.
pub(crate) fn interpolate(
    hrtf: &Hrtf,
    neighborhood: &Neighborhood,
    nearest_idx: usize,
    position: &Point3,
    filter: &mut Filter,
) -> Option<(f32, f32)> {
    let dims = hrtf.dimensions();
    let c = dims.c as usize;

    if dims.r < 2 || nearest_idx >= dims.m as usize {
        return None;
    }

    let source_pos = &hrtf.source_position.values;

    // Get the nearest position
    let nearest_offset = nearest_idx * c;

    if nearest_offset + 2 >= source_pos.len() {
        return None;
    }

    let nearest_pos: Point3 = [
        source_pos[nearest_offset],
        source_pos[nearest_offset + 1],
        source_pos[nearest_offset + 2],
    ];

    // Calculate distance to nearest
    let nearest_dist = distance(&nearest_pos, position);

    // If very close (exact match), just return the nearest filter
    if nearest_dist < 1e-6 {
        return copy_measurement(hrtf, nearest_idx, filter);
    }

    // Get neighbors
    let neighbors = neighborhood.get(nearest_idx)?;

    // Collect points with their distances and weights. At most 7: nearest + 6 neighbors.
    let mut points: ArrayVec<(usize, f32), 7> = ArrayVec::new();
    points.push((nearest_idx, 1.0 / nearest_dist));

    // Add the closer neighbor from each directional pair
    add_closer_neighbor(
        &mut points,
        neighbors.phi_plus,
        neighbors.phi_minus,
        position,
        source_pos,
        c,
    );
    add_closer_neighbor(
        &mut points,
        neighbors.theta_plus,
        neighbors.theta_minus,
        position,
        source_pos,
        c,
    );
    add_closer_neighbor(
        &mut points,
        neighbors.radius_plus,
        neighbors.radius_minus,
        position,
        source_pos,
        c,
    );

    // Compute weight sum for normalization
    let weight_sum: f32 = points.iter().map(|(_, w)| w).sum();

    if weight_sum < 1e-10 {
        return copy_measurement(hrtf, nearest_idx, filter);
    }

    filter.left.fill(0.0);
    filter.right.fill(0.0);

    let global_delays = hrtf.global_delays();
    let (mut delay_left, mut delay_right) = global_delays.unwrap_or_default();

    for &(idx, weight) in &points {
        let norm_weight = weight / weight_sum;

        if let Some((left, right)) = stereo_taps(hrtf, idx) {
            add_weighted(&mut filter.left, left, norm_weight);
            add_weighted(&mut filter.right, right, norm_weight);
        }

        if global_delays.is_none() {
            let (left, right) = hrtf.delays_at(idx);
            delay_left += left * norm_weight;
            delay_right += right * norm_weight;
        }
    }

    Some((delay_left, delay_right))
}

/// Accumulate only the taps that fit in this ear's output buffer.
fn add_weighted(output: &mut [f32], taps: &[f32], weight: f32) {
    for (out, &tap) in output.iter_mut().zip(taps) {
        *out += tap * weight;
    }
}

/// Add the closer neighbor from a directional pair to the points list.
fn add_closer_neighbor(
    points: &mut ArrayVec<(usize, f32), 7>,
    neighbor_a: Option<usize>,
    neighbor_b: Option<usize>,
    position: &Point3,
    source_pos: &[f32],
    c: usize,
) {
    let mut best_idx = None;
    let mut best_dist = f32::MAX;

    for idx in [neighbor_a, neighbor_b].into_iter().flatten() {
        let offset = idx * c;
        if offset + 2 >= source_pos.len() {
            continue;
        }
        let pos: Point3 = [
            source_pos[offset],
            source_pos[offset + 1],
            source_pos[offset + 2],
        ];
        let dist = distance(&pos, position);
        if dist < best_dist {
            best_dist = dist;
            best_idx = Some(idx);
        }
    }

    if let Some(idx) = best_idx
        && best_dist > 1e-10
    {
        points.push((idx, 1.0 / best_dist));
    }
}

/// Borrow the first two receivers of a measurement from the M × R × N tap array.
fn stereo_taps(hrtf: &Hrtf, idx: usize) -> Option<(&[f32], &[f32])> {
    let n = hrtf.filter_len();
    let offset = idx * hrtf.r() as usize * n;
    let taps = hrtf.data_ir.values.get(offset..offset + 2 * n)?;

    Some(taps.split_at(n))
}

/// Copy one measurement's taps and return the per-ear delays in samples.
pub(crate) fn copy_measurement(hrtf: &Hrtf, idx: usize, filter: &mut Filter) -> Option<(f32, f32)> {
    let (left, right) = stereo_taps(hrtf, idx)?;

    for (output, taps) in [(&mut filter.left, left), (&mut filter.right, right)] {
        let len = output.len().min(taps.len());
        output[..len].copy_from_slice(&taps[..len]);
        output[len..].fill(0.0);
    }

    Some(hrtf.delays_at(idx))
}

/// Calculate euclidean distance between two points.
#[inline]
fn distance(a: &Point3, b: &Point3) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_distance() {
        assert!((distance(&[0.0, 0.0, 0.0], &[1.0, 0.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!((distance(&[0.0, 0.0, 0.0], &[3.0, 4.0, 0.0]) - 5.0).abs() < 1e-6);
    }
}
