import {
  displayName,
  jsonResponse,
  model,
  parseSymptoms,
  predict,
  symptomsToRow,
} from "./model.mjs";

export default async (request) => {
  if (request.method !== "POST") {
    return jsonResponse({ error: "Method not allowed" }, 405);
  }

  let payload;
  try {
    payload = await request.json();
  } catch {
    return jsonResponse({ error: "Request body must be valid JSON." }, 400);
  }

  const symptoms = payload?.symptoms ?? [];
  const freeText = payload?.freeText ?? "";

  if (!Array.isArray(symptoms) || !symptoms.every((item) => typeof item === "string")) {
    return jsonResponse({ error: "symptoms must be a list of strings" }, 400);
  }

  if (typeof freeText !== "string") {
    return jsonResponse({ error: "freeText must be a string" }, 400);
  }

  const combinedSymptoms = symptoms.concat(parseSymptoms(freeText));
  const { row, unknown } = symptomsToRow(combinedSymptoms, model.features);

  if (!Object.values(row).some(Boolean)) {
    return jsonResponse({ error: "Select or type at least one supported symptom." }, 400);
  }

  return jsonResponse({
    selectedSymptoms: Object.entries(row)
      .filter(([, selected]) => selected)
      .map(([symptom]) => ({
        id: symptom,
        label: displayName(symptom),
      })),
    unknownSymptoms: unknown,
    predictions: predict(row).slice(0, 5),
  });
};

export const config = {
  path: "/api/predict",
};
