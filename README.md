# GeoParsePhi

**Objective**: As a hobby project, fine-tune Microsoft's 4B parameter language model, [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct), for the purpose of basic geoparsing. You can use it in a Hugging Face Space [here](https://huggingface.co/spaces/ianro04/GeoParsePhi).

Geoparsing is an NLP task consisting of two parts: extraction (toponym recognition) and resolution (toponym resolution). Toponym recognition is an extension of named entity recognition (NER), where a language model extracts named entities (in this case, places) from a piece of text. Toponym resolution selects from a group of candidates for a set of named entities within the text's context.

This project's dataset is licensed under the [CC-BY-SA-4.0 license for Wikipedia/Wikivoyage data](https://huggingface.co/datasets/ianro04/wiki-geoparse-sft/blob/main/LICENSE.wikipedia-geotagged), while the model, space, and Jupyter Notebook used to train the original model falls under the [MIT License](LICENSE).

([Kaggle Notebook](https://www.kaggle.com/code/cloudeerie/geoparsephi/) | [Hugging Face Model Page](https://huggingface.co/ianro04/GeoParsePhi) | [Hugging Face Dataset Page](https://huggingface.co/datasets/ianro04/wiki-geoparse-sft))
