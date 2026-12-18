# Khamas v2 teacher model card

**Status** — Source distribution. The historical checkpoint is unavailable in this package and has no public weight license here. Reported scores describe a previous training run. They do not certify a newly exported file.

## Intended use

Offline separation for close listening, transcription assistance and Carnatic music research. Listen to violin phrases against the original mix before teaching them. The model estimates waveforms. It does not identify Sa, classify ragas, label swaras or validate gamaka intonation.

| Network output | File | Reference |
| --- | --- | --- |
| drums | percussion.wav | Combined percussion, including mridangam and ghatam |
| bass | tanpura.wav | Tanpura drone |
| other | violin.wav | Violin |
| vocals | vocals.wav | Lead voice |

Architecture is four-source HTDemucs with 41,984,456 parameters. The export requires FP32 tensors. Audio is stereo at 44,100 Hz. Inference uses 7.8-second segments, 25% overlap and mixture mean and standard deviation normalization. The default disables random time shifts. Use `--shifts 1` to match the evaluation setting.

## Training

The v1 run adapted the stock model on Concert 01 songs 03–07. Song 02 was validation and song 01 was test. The v2 teacher started from v1 and used the first four concerts in Sanidha, totaling approximately 5.22 hours across 25 songs. All six songs from Concert 03 and Concert 01 song 01 were test. One additional song per remaining concert was validation, leaving 15 training and three validation songs. V2 used waveform L1, Adam at 0.00005, cross-song remix, gain changes, sign flips, channel swaps and simulated microphone augmentation. Early stopping occurred at epoch 29. The best reported validation mean SDR was 12.20 dB.

## Historical results

Mean full-track signal-to-distortion ratio in dB across six songs from held-out Concert 03. Higher is better. The mic simulation applies room impulse response, phone equalization and 20 dB pink noise. It scores against reverberant references. Silent reference stems are excluded.

| Model and condition | Vocals | Violin | Percussion | Tanpura |
| --- | ---: | ---: | ---: | ---: |
| v1 clean | 9.96 | 7.25 | 11.42 | 0.69 |
| v2 clean | 11.13 | 8.81 | 12.62 | 2.03 |
| v1 simulated mic | 8.04 | 5.79 | 9.29 | −4.69 |
| v2 simulated mic | 9.56 | 7.78 | 10.49 | −3.89 |

On Concert 01 song 01, clean v2 violin SDR was 7.51 dB, slightly below v1 at 7.63 dB. The historical comparison comes from the Khamas v2 evaluation dated December 12, 2026. The original run used one random time shift, so a rerun may differ.

## Limitations

Only one entire concert was held out. The results cannot establish accuracy for a new artist, venue, instrument lineup or live phone recording. Voice and violin can bleed into each other, especially when both follow the same phrase. The negative simulated-mic score for tanpura indicates substantial reconstruction error. Listen at a conservative volume. Floating-point files may contain peaks above full scale.
