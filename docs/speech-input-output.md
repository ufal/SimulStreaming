# Speech-to-text: simulation modes, output and server

This is the same for [Whisper](whisper.md) and [Canary](canary.md).

## Simulation modes

- default mode, no special option: real-time simulation from file, computationally aware. The chunk size is `MIN_CHUNK_SIZE` or larger, if more audio arrived during last update computation.

- `--comp_unaware` option: computationally unaware simulation. It means that the timer that counts the emission times "stops" when the model is computing. The chunk size is always `MIN_CHUNK_SIZE`. The latency is caused only by the model being unable to confirm the output, e.g. because of language ambiguity etc., and not because of slow hardware or suboptimal implementation. We implement this feature for finding the lower bound for latency.

- `--start_at START_AT`: Start processing audio at this time. The first update receives the whole audio by `START_AT`. It is useful for debugging, e.g. when we observe a bug in a specific time in audio file, and want to reproduce it quickly, without long waiting.

- offline mode, to process whole audio with maximum quality, is not available yet. Instead, try large `--min-chunk-size` and `--frame-threshold`.


## Output format

### Default: JSONL

Default stdout is jsonl. The command incrementally processes incoming audio chunks. After each chunk, there can be either:
- no output
- a line with partial text output, like

```
{"start": 0.332, "end": 0.832, "text": " And so,", "tokens": [400, 370, 11], "words": [{"start": 0.332, "end": 0.332, "text": " And", "tokens": [400]}, {"start": 0.532, "end": 0.532, "text": " so", "tokens": [370]}, {"start": 0.832, "end": 0.832, "text": ",", "tokens": [11]}], "is_final": false, "emission_time": 2.246028423309326}
```

- a line indicating end of voiced segment without any text update: 

```
{"is_final": true, "emission_time": 3.060192108154297}
```

Explanation of json fields:

```
{
  # start and end timestamps, in seconds, of a segment of the source audio where this partial output was detected by the model. 
  # Warning: it may be inaccurate but good enough for some applications.
  "start": 0,  
  "end": 0.68,  


  # the partial text output produced in this update
  "text": " And so",  # the partial text output produced by this update
  "tokens": [  # list of token ids of text, used by the tokenizer of the model
    400,
    370
  ],

  # text segmented for more detailed word-level view
  "words": [  
    {
      "start": 0,  
      "end": 0,
      "text": " And",
      "tokens": [  
        400
      ]
    },
    {
      "start": 0.68,
      "end": 0.68,
      "text": " so",
      "tokens": [
        370
      ]
    }
  ],


  # a flag indicating end of voice at the end of segment in the original audio
  # this is used only with --vac option (Voice Activity Controller)
  "is_final": false,

  # simulation time, in seconds, when this line of output was produced
  # - in computational aware simulation: real time from the beginning of process  
  # - in computatational unaware simulation: length of incoming audio
  "emission_time": 1.9224984645843506
}
```

With Canary, `words` is currently always empty, so `start` and `end` are only the beginning of the audio buffer.

`is_final` is there only with `--vac`. [LLM translation](translation.md) needs it.

### Simple text, with `--out-txt` option:

For back dependency, and for better eye-readable output for debugging, there is option for this format:

```
2246.5429 332 832  And so,
3468.0274 1032 1712  my fellow Americans
4637.6612 2172 3272 , ask
```

On each line, there are 3 space-delimited columns: 
- 1. emission time, in milliseconds
- 2.-3. start and end timestamps, in milliseconds

After these three columns, there is one space, and then the text. Notice that the text may start with a space, as the first line " And so,", or may not, as the 3rd line ", ask".

End of voice or word-level segments are not indicated in this format.

## Server

The server receives raw audio over TCP: 16 kHz, mono, signed 16-bit little-endian (S16_LE), without any header. Unlike in the simulation from file, the audio is not converted, so the client must send it in this format.

Only computationally aware simulation is available with server. The option `--out-txt` produces only 2 timestamps columns, the beginning and end timestamps in the input audio. Emission time is not available.

**Linux** client example:

```
arecord -f S16_LE -c1 -r 16000 -t raw -D default | nc localhost 43001
```

- `arecord` sends realtime audio from a sound device (e.g. mic) in this format. On other operating systems, use another alternative.

- nc is netcat with server's host and port

**Audio file** in any format, sent to the server in real time:

```
ffmpeg -loglevel error -re -i audio.mp3 -af apad=pad_dur=2 -f s16le -ar 16000 -ac 1 - | nc localhost 43001
```

- `-af apad=pad_dur=2` adds 2 seconds of silence. Without it, the server may not output the last words.

**Windows/Mac**: `ffmpeg` may substitute `arecord`.
