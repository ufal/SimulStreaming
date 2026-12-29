#!/usr/bin/env python3

import copy
import glob
import json
import os
import argparse
import csv
from dataclasses import dataclass, field, is_dataclass, fields
from typing import Optional, List, Tuple


import numpy as np
import torch


# NeMo logs to stdout by default, but there is our output. It must be set before NeMo is imported.
os.environ["NEMO_REDIRECT_LOGS_TO_STDERR"] = "1"

from nemo.collections.asr.models import ASRModel
from nemo.collections.asr.models.aed_multitask_models import parse_multitask_prompt
from nemo.collections.asr.parts.submodules.multitask_decoding import MultiTaskDecodingConfig
from nemo.collections.asr.models.aed_multitask_models import MultiTaskTranscriptionConfig
from simulstreaming.whisper.whisper_streaming.base import OnlineProcessorInterface


import logging

from simulstreaming.utils.lang_args import add_src_lang, add_tgt_lang

BOW_PREFIX = "\u2581"
CANARY_PRETRAINED_NAME = "nvidia/canary-1b-v2"

logger = logging.getLogger(__name__)

def flatten_list(list):
    flattened =[]
    for chunk in list:
        flattened.extend(chunk)

    return flattened

@dataclass
class StreamingConfig:
    audio_max_len: int
    frame_threshold: int
    max_context_len: int
    xatt_layer: int = -2 # Layer to take cross attentions from

# languages supported by canary-1b-v2
CANARY_LANGS = ["bg", "cs", "da", "de", "el", "en", "es", "et", "fi", "fr", "hr", "hu", "it", 
                "lt", "lv", "mt", "nl", "pl", "pt", "ro", "ru", "sk", "sl", "sv", "uk"]

def simulcanary_args(parser: argparse.ArgumentParser):
    group = parser.add_argument_group('Canary-v2 arguments')
    group.add_argument('--model_path', type=str, default=None, 
                        help='The file path to the Canary .nemo model. If not present on the filesystem, the model is downloaded automatically. Does not download twice')
    group.add_argument("--beams","-b", type=int, default=1, help="Number of beams for beam search decoding. If 1, greedy is used.")
    group.add_argument("--decoder",type=str, choices=["beam", "greedy"], default=None, help="Override automatic selection of beam or greedy decoder. "
                        "If beams > 1 and greedy: invalid.")

    group = parser.add_argument_group('Audio buffer')
    group.add_argument('--audio_max_len', type=float, default=30.0, 
        help='Max length of the audio buffer, in seconds.')
    group.add_argument('--max_context_len', type=float, default=256, 
        help='Max context length in tokens for the decoder')

    group = parser.add_argument_group('AlignAtt argument')
    group.add_argument('--frame_threshold', type=int, default=4, 
        help='Threshold for the attention-guided decoding. The AlignAtt policy will decode only ' \
            'until this number of encoder frames from the end of audio. In frames: in one second of 16kHz input there is ceil(16000 / 16000*0.01 / 8) = 13 frames.')
    group.add_argument('--strip_incomplete_words', action='store_true', default=False,
        help='If set, trailing incomplete words are stripped '
             'from the AlignAtt output before emission.')

    group = parser.add_argument_group('Prompt and context')
    add_src_lang(group, dest="source_lang", default="en", choices=CANARY_LANGS, help='Source language of the input.')
    add_tgt_lang(group, dest="target_lang", default="en", choices=CANARY_LANGS, help='Target language of the output.')
    group.add_argument('--task', type=str, choices=["transcribe", "translate"], default=None, 
        help='Transcribe or translate. By default, it is translate if the source and target languages differ, otherwise transcribe. '
             'canary-1b-v2 follows only the languages, not the task.')
    group.add_argument('--decoder_context', action='store_true', default=False, 
        help='If set, outputs from the previous hypothesis outside of the current '
             'audio_history are transferred to the <decodercontext> ')

def simul_asr_factory(args):
    logger.setLevel(args.log_level)
    if args.source_lang != args.target_lang and "en" not in (args.source_lang, args.target_lang):
        logger.warning(f"Canary is not trained to translate from {args.source_lang} to {args.target_lang}, only from and to English. "
                       "This is zero-shot translation, the quality may be low.")
    lang_task = "transcribe" if args.source_lang == args.target_lang else "translate"
    if args.task is None:
        args.task = lang_task
    elif args.task != lang_task:
        logger.warning(f"--task {args.task} does not match the languages, {args.source_lang} to {args.target_lang}. "
                       f"canary-1b-v2 follows the languages, so it will {lang_task}.")
    decoder = args.decoder

    if args.beams > 1:
            if decoder == "greedy":
                raise ValueError("Invalid 'greedy' decoder type for beams > 1. Use 'beam'.")
            elif decoder is None or decoder == "beam":
                decoder = "beam"
    else:
        if decoder is None:
            decoder = "greedy"
        elif decoder not in ("beam","greedy"):
            raise ValueError("Invalid decoder type. Use 'beam' or 'greedy'.")
    
    a = { v:getattr(args, v) for v in ["model_path", "decoder", "frame_threshold", "max_context_len", "audio_max_len", "beams", "task",
                                        'source_lang', 'target_lang'
                                       ]}

    a["decoder"] = decoder
    a["strip_incomplete_words"] = getattr(args, "strip_incomplete_words", False)
    a["decoder_context"] = getattr(args, "decoder_context", False)
    
    asr = SimulCanaryASR(**a)
    return asr, SimulCanaryOnline(asr)

class SimulCanaryASR:
    def __init__(
        self, 
        model_path, 
        decoder, 
        frame_threshold, 
        max_context_len, 
        audio_max_len, 
        beams, 
        task, 
        source_lang, 
        target_lang,
        strip_incomplete_words: bool = False,
        decoder_context: bool = False,
    ):
        if model_path is not None:
            self.model = ASRModel.restore_from(restore_path=model_path)
        else:
            self.model = ASRModel.from_pretrained(model_name=CANARY_PRETRAINED_NAME)

        self.device = next(self.model.parameters()).device
        self.sample_rate = self.model.cfg.preprocessor.sample_rate

        self.strip_incomplete_words = strip_incomplete_words
        self.decoder_context = decoder_context

        # Setup decoding strategy
        if hasattr(self.model, 'change_decoding_strategy'):
            multitask_decoding = MultiTaskDecodingConfig()
            multitask_decoding.strategy = decoder
            multitask_decoding.compute_hypothesis_token_set = True
            multitask_decoding.return_xattn_scores = True
            multitask_decoding.beam.beam_size = beams

            self.model.change_decoding_strategy(multitask_decoding)

        #override default transcribe values with this
        self.multitask_transcription_conf = MultiTaskTranscriptionConfig(
            batch_size=1, # Batch size is one, one input stream per connection
            return_hypotheses=True, # return Hypothesis class
            enable_chunking=False, # Disable chunking because we need cross-attention scores
            timestamps=True,
            verbose=False,
        )

        self.default_prompt = {'source_lang': source_lang, 'target_lang': target_lang, 'task': task}

        self.cfg = StreamingConfig(
            audio_max_len=audio_max_len,
            frame_threshold=frame_threshold,
            max_context_len=max_context_len,
            xatt_layer=self.model.cfg.decoding.get("xatt_scores_layer", -2),
        )

    def warmup(self, audio):
        self.model.transcribe(audio)

    def construct_prompt(self, context, prefix):
        """
        Build input prompt and return decoder_input_ids
        """

        default_turns = self.model.prompt.get_default_dialog_slots()
        default_slots = copy.deepcopy(default_turns[0]["slots"])
        default_slots["decodercontext"] = self.model.tokenizer.ids_to_text(context)
        default_slots["source_lang"] = self.default_prompt['source_lang']
        default_slots["target_lang"] = self.default_prompt['target_lang']
        default_slots["task"] = self.default_prompt['task']

        # Build the turns
        turns = [
            {
                "role": "user", "slots": default_slots
            },
            {
                "role": "user_prefix",
                "slots": {
                    "prefix": f"{self.model.tokenizer.ids_to_text(prefix)}"
                },
            },
        ]
        
        # Make a copy of the transcription config and set its prompt field
        cfg_copy = copy.deepcopy(self.multitask_transcription_conf)
        cfg_copy.prompt = turns

        encoded = self.model.prompt.encode_dialog(turns=turns)
        decoder_input_ids = encoded["context_ids"].unsqueeze(0).to(self.device)

        return cfg_copy, decoder_input_ids

class SimulCanaryOnline(OnlineProcessorInterface):
    def __init__(self, asr: SimulCanaryASR):
        self.asr = asr
        self.model = asr.model
        self.cfg = asr.cfg
        self._init_stream_state()
        self.sample_rate = asr.sample_rate
        self.strip_incomplete_words = asr.strip_incomplete_words
        self.decoder_context = asr.decoder_context
        self.init()

    def init(self, offset=None):
        self.is_last = False
        self._init_stream_state(offset=offset if offset is not None else 0.0)

    def _init_stream_state(self, offset: float = 0.0):
        self.context_buffer = []
        self.output_history = []
        self.audio_chunks = []
        self.audio_history = []
        self.audio_buffer_offset = offset

    def insert_audio_chunk(self, audio):
        if audio is None:
            return
        
        self.audio_chunks.append(audio)

    def _concat_audio_chunks(self):
        if not self.audio_chunks:
            return None
        
        return np.concatenate(self.audio_chunks, axis=0)

    def _preprocess(self, audio):
        if audio is not None:
            self.audio_history.append(audio)

        return np.concatenate(self.audio_history, axis=0)

    def normalize_attn(self, attn: torch.Tensor):
        """
        Normalize the cross-attention scores along the frame dimension to avoid attention sinks.
        """
        std = attn.std(axis=0)
        std[std == 0.] = 1.0
        mean = attn.mean(axis=0)
        return (attn - mean) / std

    def update_history(self, output: List[int]):
        """
        Update audio history based on the audio_max_len. Push previous output to the output history.
        """

        if output is not None:
            self.output_history.append(output)
        else:
            self.output_history.append([])

        total_audio_len = sum(len(audio_chunk) for audio_chunk in self.audio_history)
        while (total_audio_len / self.sample_rate > self.cfg.audio_max_len and
            self.audio_history and
            self.output_history):

            removed_chunk = self.audio_history.pop(0)

            self.audio_buffer_offset += len(removed_chunk) / self.sample_rate
            
            total_audio_len -= len(removed_chunk)
            removed_out_prefix = self.output_history.pop(0)
            if self.decoder_context:
                self.context_buffer.append(removed_out_prefix)

        total_context_len = sum(len(chunk) for chunk in self.context_buffer)
        while total_context_len > self.cfg.max_context_len:
            removed = self.context_buffer.pop(0)
            total_context_len -= len(removed)

    def _strip_incomplete_words(self, tokens: List[str]) -> List[str]:
        """
        Remove last incomplete word(s) from the new hypothesis.
        """

        tokens_to_write = []
        # iterate from the end and count how many trailing tokens to drop
        num_tokens_incomplete = 0
        for tok in reversed(tokens):
            num_tokens_incomplete += 1
            if tok.startswith(BOW_PREFIX):
                # slice off the trailing incomplete tokens
                tokens_to_write = tokens[:-num_tokens_incomplete]
                break

        return tokens_to_write

    def alignatt_policy(self, generated_tokens, cross_attn) -> List[str]:
        """
        Apply the AlignAtt policy by cutting off tokens whose attention falls
        beyond the allowed frame range.
        The AlignAtt policy was introduced in:
            S. Papi, et al. 2023. *"AlignAtt: Using Attention-based Audio-Translation
            Alignments as a Guide for Simultaneous Speech Translation"*
            (https://www.isca-archive.org/interspeech_2023/papi23_interspeech.html)
        """
        # Select attention scores corresponding to the new generated tokens
        cross_attn = cross_attn[-len(generated_tokens):, :]
        selected_tokens = generated_tokens

        # Find the frame to which each token mostly attends to
        most_attended_frames = torch.argmax(cross_attn, dim=1)
        cutoff = cross_attn.size(1) - self.cfg.frame_threshold

        # Find the first token that attends beyond the cutoff frame
        invalid_tok_ids = torch.where(most_attended_frames >= cutoff)[0]

        # Truncate tokens up to the first invalid alignment (if any)
        if len(invalid_tok_ids) > 0:
            selected_tokens = selected_tokens[:invalid_tok_ids[0]]

            # Strip incomplete words(if set as a param)
            if self.strip_incomplete_words:
                selected_tokens = self._strip_incomplete_words(selected_tokens)

        return selected_tokens

    def _group_tokens_into_words(
        self,
        token_strings: List[str],
        token_ids: List[int],
    ) -> List[List[int]]:
        """
        Group (token_string, token_id) pairs into words using BOW_PREFIX as a
        word-boundary marker.  Returns a list whose i-th entry is the list of
        token IDs that belong to the i-th word.

        Example
        -------
        token_strings = ["▁Hello", "▁world", "!"]
        → [[id_Hello], [id_world, id_!]]
        """
        words = []
        current_ids = []

        for tok_str, tok_id in zip(token_strings, token_ids):
            if tok_str.startswith(BOW_PREFIX):
                if current_ids:
                    words.append(current_ids)
                current_ids = [tok_id]
            else:
                current_ids.append(tok_id)

        if current_ids:
            words.append(current_ids)

        return words

    def _build_word_timestamps(
        self,
        token_strings: List[str],
        token_ids: List[int],
        canary_ts_words: List[dict],
    ) -> List[dict]:
        """
        Merge the token grouping with Canary's word-level timestamp list.

        Parameters
        ----------
        token_strings:
            Decoded token strings.
        token_ids:
            token IDs corresponding to token_strings.
        canary_ts_words:
            The timestamps word list produced by the model.
        """
        word_token_groups = self._group_tokens_into_words(token_strings, token_ids)

        # The number of words we can emit is limited by the shorter of the two
        # lists: our token grouping may have fewer entries than canary_ts_words
        n_words = min(len(word_token_groups), len(canary_ts_words))

        result = []
        for i in range(n_words):
            ts = canary_ts_words[i]
            result.append({
                'start': ts['start'] + self.audio_buffer_offset,
                'end':   ts['end']   + self.audio_buffer_offset,
                'text':  ts['word'],
                'tokens': word_token_groups[i],
            })

        return result

    def _modify_emit_text(self, tokens: List[str]) -> str:
        #Add space if the first emitted token is not a continuation of the previous
        if len(tokens) > 0 and tokens[0].startswith(BOW_PREFIX):
            return f" {self.model.tokenizer.tokens_to_text(tokens)}"

        return self.model.tokenizer.tokens_to_text(tokens) 

    def process_iter(self):
        speech = self._concat_audio_chunks()
        self.audio_chunks = []

        if speech is None and not self.audio_history:
            # no audio since init, e.g. finish() after a recording without speech
            return {}

        input_speech = self._preprocess(speech)

        flattened_history = flatten_list(self.output_history)
        flattened_context = flatten_list(self.context_buffer)

        override_config, decoder_input_ids = self.asr.construct_prompt(
            context=flattened_context,
            prefix=flattened_history
        )

        output = self.model.transcribe(
            input_speech,
            override_config=override_config
        )

        generated_tokens = output[0].y_sequence.detach().cpu().tolist()
        
        xatt_raw = output[0].xatt_scores[self.cfg.xatt_layer]
        xatt_mean = xatt_raw.mean(dim=0)
        xatt_norm = self.normalize_attn(xatt_mean)

        if self.is_last:
            selected_output = output[0].tokens
        else:
            selected_output = self.alignatt_policy(output[0].tokens, xatt_norm)

        selected_ids: List[int] = generated_tokens[:len(selected_output)]

        #Text to emit
        text = self._modify_emit_text(selected_output)

        self.update_history(selected_ids)

        # Combine timestamps with token grouping to get word-level timestamps
        canary_ts_words: List[dict] = []
        if output[0].timestamp and 'word' in output[0].timestamp:
                    canary_ts_words = output[0].timestamp['word']

        words = self._build_word_timestamps(
            token_strings=selected_output,
            token_ids=selected_ids,
            canary_ts_words=canary_ts_words,
        )

        if words:
            seg_start = words[0]['start']
            seg_end   = words[-1]['end']
        else:
            seg_start = self.audio_buffer_offset
            seg_end   = self.audio_buffer_offset

        return {
            "start":  seg_start,
            "end":    seg_end,
            "text":   text,
            "tokens": selected_ids,
            "words":  words,
        }

    def finish(self):
        logger.info("Finish")
        self.is_last = True
        o = self.process_iter()

        self.context_buffer = []
        self.is_last = False

        return o

if __name__ == "__main__":

    from simulstreaming.whisper.whisper_streaming.whisper_online_main import main_simulation_from_file
    main_simulation_from_file(simul_asr_factory, add_args=simulcanary_args)
