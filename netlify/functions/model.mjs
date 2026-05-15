import model from "../../disease_model.json" with { type: "json" };

function displayName(symptom) {
  const smallWords = new Set(["of", "and", "or"]);
  return symptom
    .replaceAll("_", " ")
    .split(" ")
    .map((word) => smallWords.has(word) ? word : word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

function normalizeSymptom(value) {
  return value.trim().toLowerCase().replaceAll("-", "_").replaceAll(" ", "_");
}

function parseSymptoms(rawSymptoms) {
  return rawSymptoms
    .replaceAll("|", ",")
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean);
}

function symptomsToRow(symptoms, features) {
  const featureSet = new Set(features);
  const normalized = symptoms
    .filter((symptom) => symptom.trim())
    .map(normalizeSymptom);
  const unknown = [...new Set(normalized.filter((symptom) => !featureSet.has(symptom)))].sort();
  const selected = new Set(normalized.filter((symptom) => featureSet.has(symptom)));
  const row = Object.fromEntries(features.map((feature) => [feature, selected.has(feature) ? 1 : 0]));
  return { row, unknown };
}

function probabilitiesFromLogScores(scores) {
  const maxScore = Math.max(...Object.values(scores));
  const expScores = Object.fromEntries(
    Object.entries(scores).map(([label, score]) => [label, Math.exp(score - maxScore)]),
  );
  const total = Object.values(expScores).reduce((sum, score) => sum + score, 0);
  return Object.entries(expScores)
    .map(([disease, score]) => ({ disease, probability: score / total }))
    .sort((a, b) => b.probability - a.probability);
}

function predict(row) {
  const scores = {};

  for (const label of model.classes) {
    let score = Math.log(model.priors[label]);
    const likelihoods = model.likelihoods[label];

    for (const feature of model.features) {
      const probability = likelihoods[feature];
      score += Math.log(row[feature] ? probability : 1 - probability);
    }

    scores[label] = score;
  }

  return probabilitiesFromLogScores(scores);
}

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "content-type": "application/json",
      "cache-control": "no-store",
    },
  });
}

export {
  displayName,
  jsonResponse,
  model,
  parseSymptoms,
  predict,
  symptomsToRow,
};
