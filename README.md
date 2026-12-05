# When the passage has no answer

[![Built on QuiddityML](https://img.shields.io/badge/Built%20on-QuiddityML-e8b44a)](https://quiddityml.com)

An extractive QA model copies its answer from a passage, so it returns some span even when the passage says nothing about the question. Build one, catch it answering the unanswerable, and teach it to abstain.

![When the passage has no answer](images/step-2.png)
![When the passage has no answer](images/step-7.png)
![When the passage has no answer](images/step-8.png)

## What I found

The first model achieved an exact match of 0.88 and a token F1 of 0.90, meaning its predictions were usually very close to the correct answers, even if they sometimes contained extra words. However, it always returned an answer span, even for unanswerable questions, because its architecture was designed to predict a start and end position and had no null-answer option. Training with unanswerable questions and a [NONE] position enabled the model to abstain from answering. I would choose τ = 0, as it provides a good balance: it abstains on 86% of unanswerable questions while retaining an exact match of 0.765 on answerable questions. The cost is a reduction in exact match from 0.88 to 0.765.

## What I built

Your QA model picks answer spans out of passages, your scorer grades them with exact match and token F1, and a null score lets the model abstain when the passage has no answer.

## Skills

- Extractive question answering
- Exact match and F1
- Span selection
- Abstention

## Run it

```bash
pip install -r requirements.txt
jupyter notebook project.ipynb
```

---

Built step by step on [QuiddityML](https://quiddityml.com), the ML course where you learn by building. Natural Language Processing, Unit 6: NLP Tasks.
