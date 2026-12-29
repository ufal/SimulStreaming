# Canary speech-to-text

Canary transcribes 25 European languages, and translates between them and English. It uses the model [canary-1b-v2](https://huggingface.co/nvidia/canary-1b-v2) with the AlignAtt simultaneous policy.

## Installation

```bash
pip install -r requirements_canary.txt
```
**Lighter installation**

For slightly lighter installation, remove `torchaudio`. Then you can not use the Silero VAD controller (`--vac` option).

## Usage: Real-time simulation from audio file

```
$ python3 simulstreaming_canary.py -h
usage: simulstreaming_canary.py [-h] [--min-chunk-size MIN_CHUNK_SIZE] [--vac] [--vac-chunk-size VAC_CHUNK_SIZE]
                                [-l {DEBUG,INFO,WARNING,ERROR,CRITICAL}] [--logdir LOGDIR] [--out-txt] [--model_path MODEL_PATH]
                                [--beams BEAMS] [--decoder {beam,greedy}] [--audio_max_len AUDIO_MAX_LEN]
                                [--max_context_len MAX_CONTEXT_LEN] [--frame_threshold FRAME_THRESHOLD]
                                [--strip_incomplete_words]
                                [--src-lang {bg,cs,da,de,el,en,es,et,fi,fr,hr,hu,it,lt,lv,mt,nl,pl,pt,ro,ru,sk,sl,sv,uk}]
                                [--tgt-lang {bg,cs,da,de,el,en,es,et,fi,fr,hr,hu,it,lt,lv,mt,nl,pl,pt,ro,ru,sk,sl,sv,uk}]
                                [--task {transcribe,translate}] [--decoder_context] [--start_at START_AT] [--comp_unaware]
                                audio_path

options:
  -h, --help            show this help message and exit
  -l {DEBUG,INFO,WARNING,ERROR,CRITICAL}, --log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}
                        Set the log level
  --logdir LOGDIR       Directory to save audio segments and generated texts for debugging.
  --out-txt             Output formatted as not as jsonl but simple space-separated text: beg, end, text

WhisperStreaming processor arguments (shared for simulation from file and for the server):
  --min-chunk-size MIN_CHUNK_SIZE
                        Minimum audio chunk size in seconds. It waits up to this time to do processing. If the processing takes
                        shorter time, it waits, otherwise it processes the whole segment that was received by this time.
  --vac                 Use VAC = voice activity controller. Recommended. Requires torch.
  --vac-chunk-size VAC_CHUNK_SIZE
                        VAC sample size in seconds.

Canary-v2 arguments:
  --model_path MODEL_PATH
                        The file path to the Canary .nemo model. If not present on the filesystem, the model is downloaded
                        automatically. Does not download twice
  --beams BEAMS, -b BEAMS
                        Number of beams for beam search decoding. If 1, greedy is used.
  --decoder {beam,greedy}
                        Override automatic selection of beam or greedy decoder. If beams > 1 and greedy: invalid.

Audio buffer:
  --audio_max_len AUDIO_MAX_LEN
                        Max length of the audio buffer, in seconds.
  --max_context_len MAX_CONTEXT_LEN
                        Max context length in tokens for the decoder

AlignAtt argument:
  --frame_threshold FRAME_THRESHOLD
                        Threshold for the attention-guided decoding. The AlignAtt policy will decode only until this number of
                        encoder frames from the end of audio. In frames: in one second of 16kHz input there is ceil(16000 /
                        16000*0.01 / 8) = 13 frames.
  --strip_incomplete_words
                        If set, trailing incomplete words are stripped from the AlignAtt output before emission.

Prompt and context:
  --src-lang {bg,cs,da,de,el,en,es,et,fi,fr,hr,hu,it,lt,lv,mt,nl,pl,pt,ro,ru,sk,sl,sv,uk}
                        Source language of the input. Aliases: --src-lan, --src-language, --source-lang, --source-lan, --source-
                        language.
  --tgt-lang {bg,cs,da,de,el,en,es,et,fi,fr,hr,hu,it,lt,lv,mt,nl,pl,pt,ro,ru,sk,sl,sv,uk}
                        Target language of the output. Aliases: --tgt-lan, --tgt-language, --target-lang, --target-lan,
                        --target-language.
  --task {transcribe,translate}
                        Transcribe or translate. By default, it is translate if the source and target languages differ,
                        otherwise transcribe. canary-1b-v2 follows only the languages, not the task.
  --decoder_context     If set, outputs from the previous hypothesis outside of the current audio_history are transferred to the
                        <decodercontext>

Arguments for simulation from file:
  audio_path            Filename of 16kHz mono channel wav, on which live streaming is simulated.
  --start_at START_AT   Start processing audio at this time.
  --comp_unaware        Computationally unaware simulation.
```

**Example:**

```
python3 simulstreaming_canary.py audio.wav --src-lang en --tgt-lang en --comp_unaware --vac
```

The simulation modes and the output format are described in [speech-input-output.md](speech-input-output.md).

## Usage: Optimal parameters

The main parameters that control the trade-off between quality and latency are `--min-chunk-size` and `--frame_threshold`. Larger values usually mean higher quality and higher latency. One frame is 0.08 seconds.

These are the top-scoring settings from a grid search on the IWSLT 2026 development sets, for low (LongYAAL below 2 seconds) and high latency (below 4 seconds), in computationally unaware simulation:

| Direction | Latency | `--min-chunk-size` | `--frame_threshold` |
|---|---|---|---|
| cs→en | low | 1.5 | 8 |
| cs→en | high | 2.5 | 16 |
| en→de | low | 1.5 | 4 |
| en→de | high | 1.5 | 16 |
| en→it | low | 1.0 | 8 |
| en→it | high | 1.5 | 12 |

The values are from Table 3 of Aziz Sharipov's bachelor thesis (Charles University, 2026). They are for runs without VAD, so do not use `--vac` with them. The audio buffer was 30 seconds, which is the default `--audio_max_len`.

The [IWSLT 2026 paper](https://aclanthology.org/2026.iwslt-1.22/) reports results with VAD (`--vac`), which had 0.5 to 2.5 lower chrF. It lists the settings only for cs→en (Table 2). The ones with the highest BLEU are `--min-chunk-size 0.5 --frame_threshold 12` for low latency, and `--min-chunk-size 2.5 --frame_threshold 20` for high latency.

## Usage: Server -- real-time from mic 

The entry point `simulstreaming_canary_server.py` has the same model options as `simulstreaming_canary.py`, plus:
- `--host` and `--port` of the TCP connection, 
- `--warmup-file`: the warmup audio file is decoded by the model after the model is loaded because without that, processing of the very first input chunk may take longer.

See the help message (`-h` option).

The usage from microphone and the server output are described in [speech-input-output.md](speech-input-output.md#server).


## Usage: Docker simulstream

As a part of IWSLT 2026, a [simulstream](https://github.com/hlt-mt/simulstream) processor was also implemented and packaged into an [image](https://hub.docker.com/r/azizortega/canary-alignatt). 

### Run the server

**Install**: first consult the [simulstream](https://github.com/hlt-mt/simulstream) documentation and install all the required dependencies.

Parameters are set via environment variables at runtime.

```bash
docker run --rm --gpus=all -p 8080:8080 \
  -e CHUNK_SIZE=<chunk> \
  -e FRAME_THRESHOLD=<frame> \
  canary-alignatt
```

### Running inference

Once the container is up, run inference:

```bash
simulstream_inference \
  --speech-processor-config http_proxy_processor.yaml \
  --wav-list-file wavs.txt \
  --src-lang <src> --tgt-lang <tgt> \
  --metrics-log-file output.jsonl
```