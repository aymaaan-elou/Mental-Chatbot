# Person 3: response generation, integration and interface

Academic prototype. Not a healthcare professional and not clinically validated.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r person3/requirements.txt
python -m person2.train_verifier
```

On Windows, activate with `venv\Scripts\activate`.

Install Ollama from https://ollama.com/download, then download the model:

```bash
ollama pull llama3.2:3b
```

The risk classifier is downloaded from Hugging Face on the first run.

## Run

From the project root:

```bash
python -m person3.app
```

Open the local address printed in the terminal (usually http://127.0.0.1:7860).
To use another local model, set `OLLAMA_MODEL`.

## Check

```bash
python -m unittest discover -s . -p "test_*.py"
python -m person3.verifier_probe
python -m person3.live_check
```

`live_check` needs the real classifier and Ollama. It only sends invented messages.

## How a message is handled

1. `RiskClassifier.predict()` scores the message.
2. `person2.pipeline.handle_message()` routes it with `country="MA"`.
3. High risk returns the fixed escalation text. The model is not called.
4. Other levels call `generate()`, then the response verifier.
5. A blocked reply, an unavailable verifier or a generator error shows the fixed fallback.

## Known limitations

- The verifier blocks new wording, so most generated replies are replaced by the fallback.
- English only. Each message is assessed without conversation history.
