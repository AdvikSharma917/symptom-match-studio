import { displayName, jsonResponse, model } from "./model.mjs";

export default async () => {
  return jsonResponse({
    symptoms: model.features.map((symptom) => ({
      id: symptom,
      label: displayName(symptom),
    })),
    classes: model.classes,
  });
};

export const config = {
  path: "/api/symptoms",
};
