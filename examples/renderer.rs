use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{
    BufferSize, OutputStreamTimestamp, SampleFormat, StreamConfig, StreamInstant,
    SupportedStreamConfigRange,
};

use anyhow::{Context, Error, bail};
use hound::WavReader;

use sofar::reader::{Filter, OpenOptions, Sofar};
use sofar::render::{
    Error as RenderError, FilterTransition, RealtimeRenderer, Renderer, RendererPlan,
};

use std::sync::mpsc::sync_channel;
use std::{env, io::Read};
use std::{thread, time};

// Rotation in radians to apply to object position every 50 ms
const ROTATION: f32 = 2.0 / 180.0 * std::f32::consts::PI;
// Single block size in frames
const BLOCK_LEN: usize = 1024;

fn main() -> Result<(), Error> {
    let args: Vec<String> = env::args().collect();

    if args.len() != 3 {
        bail!("Usage: {} MONO_WAV_FILE SOFA_FILE", args[0].clone());
    }

    let wav = &args[1];
    let sofa = &args[2];

    let reader = WavReader::open(wav).context("Open wav file failed")?;
    let spec = reader.spec();

    if spec.sample_format != hound::SampleFormat::Float || spec.channels != 1 {
        bail!("Unsupported format, must be F32, mono channel");
    }

    println!("Wave file spec: {spec:?}");

    let device = cpal::default_host()
        .default_output_device()
        .context("No default output device")?;
    let configs = device
        .supported_output_configs()
        .context("Could not query output device configurations")?;
    let stream_config = playback_config(configs, spec.sample_rate).with_context(|| {
        format!(
            "Output device does not support stereo f32 playback at the WAV rate of {} Hz",
            spec.sample_rate
        )
    })?;
    println!("Output config (f32): {stream_config:?}");

    let sofa = OpenOptions::new()
        .sample_rate(stream_config.sample_rate as f32)
        .open(sofa)
        .context("Open sofa file failed")?;

    run(&device, &stream_config, sofa, reader)
}

/// Select stereo f32 output at the WAV's rate; the callback does not resample audio.
fn playback_config(
    configs: impl IntoIterator<Item = SupportedStreamConfigRange>,
    wav_rate: u32,
) -> Option<StreamConfig> {
    let output = configs
        .into_iter()
        .filter(|range| range.channels() == 2 && range.sample_format() == SampleFormat::F32)
        .find_map(|range| range.try_with_sample_rate(wav_rate))?;

    Some(StreamConfig {
        buffer_size: BufferSize::Fixed(BLOCK_LEN as u32),
        ..output.config()
    })
}

/// Render whole DSP blocks and retain unread stereo frames between device callbacks.
///
/// After the last WAV sample, feed silence through the FIR and delay lines. Fill any
/// unused device frames with silence, and report completion only once the stream
/// clock reaches the end of the last submitted audio.
fn playback_callback(
    mut samples: impl ExactSizeIterator<Item = hound::Result<f32>>,
    mut renderer: RealtimeRenderer,
    max_delay: f32,
) -> impl FnMut(&mut [f32], OutputStreamTimestamp) -> Result<bool, Error> {
    let sample_rate = renderer.plan().sample_rate();
    let mut remaining = samples.len();

    if remaining != 0 {
        remaining += renderer.plan().filter_len() - 1 + (max_delay * sample_rate).ceil() as usize;
    }

    let mut input = [0.0; BLOCK_LEN];
    let mut left = [0.0; BLOCK_LEN];
    let mut right = [0.0; BLOCK_LEN];
    let mut next = BLOCK_LEN;
    let mut playback_end = StreamInstant::ZERO;

    move |data, ts| {
        if remaining == 0 {
            data.fill(0.0);
            return Ok(ts.callback >= playback_end);
        }

        let count = remaining.min(data.len() / 2);
        let (audio, silence) = data.split_at_mut(count * 2);
        silence.fill(0.0);

        for frame in audio.as_chunks_mut::<2>().0 {
            if next == BLOCK_LEN {
                for sample in &mut input {
                    *sample = samples.next().transpose()?.unwrap_or(0.0);
                }

                renderer.process_block(&input, &mut left, &mut right)?;
                next = 0;
            }

            *frame = [left[next], right[next]];
            next += 1;
        }

        remaining -= count;

        if remaining == 0 {
            let duration = time::Duration::from_secs_f64(count as f64 / f64::from(sample_rate));
            playback_end = ts.playback + duration;
        }

        Ok(false)
    }
}

pub fn run<R>(
    device: &cpal::Device,
    config: &StreamConfig,
    sofa: Sofar,
    reader: WavReader<R>,
) -> Result<(), Error>
where
    R: Read + Send + 'static,
{
    let sample_rate = config.sample_rate as f32;
    let filt_len = sofa.filter_len();
    let max_delay = sofa.max_delay();

    let plan = RendererPlan::builder(filt_len)
        .with_sample_rate(sample_rate)
        .with_partition_len(64)
        .build()?;

    let (mut publisher, render) = Renderer::builder(&plan)
        .with_filter_transition(FilterTransition::crossfade(32))
        .with_max_delay(max_delay)
        .build()?
        .into_realtime();

    // A short WAV can finish before the rotation worker's first update.
    let mut filter = Filter::new(filt_len);
    sofa.filter(1.0, 0.0, 0.0, &mut filter);
    publisher.publish_filter(&filter)?;

    let mut playback = playback_callback(reader.into_samples(), render, max_delay);
    let (finished, completion) = sync_channel(1);
    let stream_failed = finished.clone();
    let mut notified = false;

    let stream = device.build_output_stream(
        *config,
        move |data: &mut [f32], info: &cpal::OutputCallbackInfo| {
            if notified {
                data.fill(0.0);
                return;
            }

            let result = match playback(data, info.timestamp()) {
                Ok(false) => return,
                Ok(true) => Ok(()),
                Err(err) => {
                    data.fill(0.0);
                    Err(err)
                }
            };

            notified = true;
            let _ = finished.try_send(result);
        },
        move |err| match err.kind() {
            cpal::ErrorKind::DeviceChanged
            | cpal::ErrorKind::RealtimeDenied
            | cpal::ErrorKind::Xrun => {
                eprintln!("Audio stream: {err}");
            }
            _ => {
                let _ = stream_failed.try_send(Err(err.into()));
            }
        },
        None,
    )?;

    stream.play()?;

    let worker = thread::spawn(move || {
        let mut x: f32 = 1.0;
        let mut y: f32 = 0.0;
        let z: f32 = 0.0;

        let cos_r = f32::cos(ROTATION);
        let sin_r = f32::sin(ROTATION);

        loop {
            let new_x = x * cos_r + y * sin_r;
            let new_y = -x * sin_r + y * cos_r;
            x = new_x;
            y = new_y;

            println!("Pos: x: {x}, y: {y}");

            sofa.filter(x, y, z, &mut filter);

            match publisher.publish_filter(&filter) {
                Ok(()) => {}
                // The renderer was dropped with the stream.
                Err(RenderError::RendererDisconnected) => break,
                Err(err) => eprintln!("Failed to publish filter: {err}"),
            }

            thread::sleep(time::Duration::from_millis(50));
        }
    });

    let result = completion.recv()?;

    // Dropping the stream drops the renderer, which stops the worker.
    drop(stream);
    worker.join().expect("filter worker panicked");

    result
}
