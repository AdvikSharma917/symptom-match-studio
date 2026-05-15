# Symptom Match Studio

Symptom Match Studio is a polished, interactive disease matching demo. Users
select or type symptoms, and the app returns ranked possible disease matches
from a supervised model trained on `symptom_disease_dataset.csv`.

Live site: https://symptom-match-studio.netlify.app

Important: this project is educational. It is not 100% accurate, does not give
medical advice, and must not be used as a real diagnosis tool.

## What It Includes

- Responsive light/dark frontend with 3D-style interactive panels.
- Symptom checklist, search, typed symptom input, and clear/reset flow.
- Ranked possible matches with probability bars.
- Explicit disclaimer language to avoid false medical claims.
- Dependency-free Python backend and model code.
- Bernoulli Naive Bayes classifier trained from binary symptom columns.

## Project Structure

```text
.
├── disease_predictor.py          # Train and use the supervised model from CLI
├── web_app.py                    # Local Python web server and prediction API
├── netlify.toml                  # Netlify deployment configuration
├── disease_model.json            # Saved trained model
├── symptom_disease_dataset.csv   # Training dataset
├── netlify/functions/            # Netlify serverless prediction API
└── static/
    ├── index.html                # Frontend markup
    ├── styles.css                # Responsive light/dark UI
    ├── app.js                    # Frontend interactivity
    └── favicon.svg
```

## Run the Website Locally

```bash
python3 web_app.py
```

Open:

```text
http://127.0.0.1:8000
```

## Train the Model

```bash
python3 disease_predictor.py train
```

The script uses the symptom columns as input features and `disease` as the
supervised target. It saves the model to `disease_model.json`.

## Predict From the CLI

```bash
python3 disease_predictor.py predict "fever,cough,loss of smell,fatigue"
```

Example output:

```text
Predicted diseases:
1. COVID-19: 79.66%
2. Bronchitis: 11.69%
3. Pneumonia: 5.46%
4. Flu: 1.30%
5. Typhoid: 0.90%
```

Symptoms can be separated by commas or `|`. Spaces and hyphens are normalized,
so `loss of smell`, `loss-of-smell`, and `loss_of_smell` are treated the same.

## Supported Symptoms

```bash
python3 disease_predictor.py symptoms
```

## Deployment Note

This repo includes a Netlify deployment path. Netlify serves the frontend from
`static/` and runs `/api/symptoms` plus `/api/predict` through Netlify Functions.

Netlify settings:

```text
Publish directory: static
Functions directory: netlify/functions
Build command: leave empty
```

The original Python server remains available for local development.
