# SimulStreaming

SimulStreaming is a tool for simultaneous (aka streaming) processing of speech-to-text and LLM translation models. 

✨ Key features:
- 🌐 Multilingual: 99 Whisper source languages → 35 EuroLLM target languages.
- 📝 Translation + ASR.
- ⚡ Real-time and faster than ever: ~5-times faster than our previous release called WhisperStreaming, thanks to efficient simultaneous policy.
- 🧩 Flexible prompting & context: Supports in-domain terminology and retrieval augmented generation (RAG).
- 🎯 High quality: Simultaneous use of strong foundation models with little performance loss.
- 🔧 Simple & robust: Clean middleware design – server with mic input or file simulation.
- 💻 Feasible hardware: Optimized for 1–2 GPUs (Whisper large-v3 1.5B + EuroLLM 9B), but possible with smaller distilled models.
- 🚀🔬 For production and research: designed to process **authentic long-form speech**. 
- 🏆 State of the art 2025: the best-performing in IWSLT 2025 Simultaneous Speech Translation Shared Task.

SimulStreaming supports:
- **direct speech-to-text** using Whisper for translation from 99 into English, or for transcription in these languages.
- **cascade** of Whisper speech-to-text + EuroLLM text-to-text translation, for 35 target languages.

This diagram shows 4 example language directions that were used in IWSLT 2025. In fact, there are many more:

<p align="center">
    <img src=".img/flags-diagram.png">
</p>

More info: 
- [Background](#background) section
- Paper that describes SimulStreaming: [Simultaneous Translation with Offline Speech and LLM Models in CUNI Submission to IWSLT 2025](https://aclanthology.org/2025.iwslt-1.41/) (Macháček & Polák, IWSLT 2025)
- [BibTeX citation in ACL Anthology](https://aclanthology.org/2025.iwslt-1.41/)
- [Poster from IWSLT 2025](https://ufallab.ms.mff.cuni.cz/~machacek/iwslt25/SimulStreaming_poster_IWSLT25-1.pdf).
- Brief description at [ELITR.eu/iwslt25](https://elitr.eu/iwslt25/), including how to ask for a self-service online demo.


## How to use SimulStreaming

SimulStreaming has two components: 

- 1. Whisper speech-to-text -- in `simulstreaming/whisper`
- 2. LLM text-to-text translation  -- in `simulstreaming/translate`

Any of these components can be installed and used independently on the other, e.g. in two HW environments, but 2. expects source from 1. 

The only code used by both components are `simulstreaming/utils`. There are server utils that don't need to be installed. 

See the documentation of each component:

- [Whisper speech-to-text](docs/whisper.md)
- [Canary speech-to-text](docs/canary.md)
- [Translate with LLM](docs/translation.md)

## Background

SimulStreaming is a tool for simultaneous (aka streaming, real-time, low-latency, incremental, ...) processing of Whisper speech-to-text and EuroLLM text-to-text models that were originally designed for offline processing. 

SimulStreaming merges [Simul-Whisper](https://github.com/backspacetg/simul_whisper/) and [Whisper-Streaming](https://github.com/ufal/whisper_streaming) projects.
Simul-Whisper implemented AlignAtt with Whisper, but only using large-v2 model
for transcription. We extend it with support for translation and large-v3 model, and with beam search, prompt for injecting in-domain
terminology, and context across the 30-second processing windows. Moreover,
Simul-Whisper implements only less realistic simulation on sentence-segmented
speech. Therefore, we use the interface of Whisper-Streaming for the long-form input
simulation, both computationally unaware and aware, and from both audio file and
simple demo TCP server that can be connected to microphone. 

**Simultaneous policies: AlignAtt and LocalAgreement**

Deep learning (aka AI) models, such as Whisper or EuroLLM, are typically very robust, high-quality, but are primarily designed to process complete input. 
On the contrary, there may be models specifically designed and trained for simultaneous mode, that expects that the input is available subsequently, in chunks. 
But, simultaneous training may be difficult and may not achieve the highest quality. A paper from Papi et al. (2022) show that simultaneous translation does 
not need models trained for simultaneous mode because offline models decoded with a special algorithm for simultaneous processing, called *simultaneous policy*, achieves similar quality.

Therefore, simultaneous policies were proposed. The best-performing in 2025 is called AlignAtt. It uses encoder-decoder attention to determine, which part of source is being 
decoded at each step of decoding loop. If attention reaches a "dangerous zone" near the end of current autio buffer, decoding stops. It is continued with next input audio chunks. 

LocalAgreement is the second best-performing policy, but is much easier to implement. It confirms the longest common prefix of the output of two subsequent updates.

**The name SimulStreaming**:

The name *SimulStreaming* merges Simul-Whisper and Whisper-Streaming, but removes Whisper from the name because it does not depend only on Whisper anymore. 
There is also EuroLLM to be used in a cascade, and other models can be integrated in future without making the name obsolete.

The name SimulStreaming also aims to be understandable and used by two communities of researchers that have their own "jargon". The term *simultaneous* is used in speech translation, and *streaming* in speech recognition (ASR). SimulStreaming supports "streaming ASR" and "simultaneous translation".

**ELITR**:

SimulStreaming is one of follow up projects of [ELITR](https://elitr.eu) (European Live Translator, 2019-2022). It is designed as one of the tools in a complex distributed pipeline for long-form monologue speech transcription and translation between many languages (ref. to papers: [1](https://aclanthology.org/2020.iwltp-1.7/),[2](https://aclanthology.org/2021.mtsummit-asltrw.3/),[3](https://aclanthology.org/2021.eacl-demos.32/)). The other tools usable in such pipelines, as well as in other projects, are e.g. [Pipeliner](https://github.com/ELITR/pipeliner), [MT-wrapper](https://github.com/ELITR/mt-wrapper/), a front-end web application [online-text-flow](https://github.com/ELITR/online-text-flow), or a tool for [ASR latency evaluation](github.com/ufal/asr_latency).

## 📣 Feedback Welcome!

We, the authors of SimulStreaming from Charles University, are committed to
improving our research and the tool itself. Your experience as a user is
invaluable to us --- it can help to shape upcoming features, licensing models, and support services. 

To better understand your needs and guide the future of
SimulStreaming, we kindly ask the users, especially commercial, to fill out this **[questionnaire](https://forms.cloud.microsoft/e/7tCxb4gJfB).**

## 📄 Licence

MIT.

## 🤝 Contributions

Contributions welcome. 

A remarkable contribution project that integrates SimulStreaming is [WhisperLiveKit](https://github.com/QuentinFuxa/WhisperLiveKit).

## ✉️ Contact

[Dominik Macháček](https://ufal.mff.cuni.cz/dominik-machacek/), machacek@ufal.mff.cuni.cz

