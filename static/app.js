const state = {
  symptoms: [],
  selected: new Set(),
};

const form = document.querySelector("#prediction-form");
const symptomList = document.querySelector("#symptom-list");
const symptomSearch = document.querySelector("#symptom-search");
const freeText = document.querySelector("#free-text");
const selectionCount = document.querySelector("#selection-count");
const classCount = document.querySelector("#class-count");
const clearButton = document.querySelector("#clear-button");
const emptyState = document.querySelector("#empty-state");
const results = document.querySelector("#results");
const notice = document.querySelector("#notice");
const resultSummary = document.querySelector("#result-summary");
const themeToggle = document.querySelector("#theme-toggle");
const themeLabel = document.querySelector("#theme-label");
const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
const finePointerQuery = window.matchMedia("(hover: hover) and (pointer: fine)");

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  try {
    localStorage.setItem("theme", theme);
  } catch {
    // Storage can be disabled in strict privacy contexts; the UI still works.
  }

  const nextTheme = theme === "dark" ? "light" : "dark";
  themeToggle.setAttribute("aria-label", `Switch to ${nextTheme} mode`);
  themeLabel.textContent = nextTheme === "dark" ? "Dark" : "Light";
}

function getInitialTheme() {
  try {
    const savedTheme = localStorage.getItem("theme");
    if (savedTheme === "dark" || savedTheme === "light") {
      return savedTheme;
    }
  } catch {
    return document.documentElement.dataset.theme || "light";
  }

  return document.documentElement.dataset.theme ||
    (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
}

function formatPercent(value) {
  return new Intl.NumberFormat("en", {
    style: "percent",
    maximumFractionDigits: 1,
  }).format(value);
}

function updateSelectionCount() {
  const count = state.selected.size;
  selectionCount.textContent = `${count} selected`;
}

function renderSymptoms(filter = "") {
  const normalizedFilter = filter.trim().toLowerCase();
  const visibleSymptoms = state.symptoms.filter((symptom) =>
    symptom.label.toLowerCase().includes(normalizedFilter) ||
    symptom.id.toLowerCase().includes(normalizedFilter),
  );

  symptomList.innerHTML = "";

  if (!visibleSymptoms.length) {
    const emptyMessage = document.createElement("p");
    emptyMessage.className = "notice";
    emptyMessage.textContent = "No matching symptoms.";
    symptomList.append(emptyMessage);
    return;
  }

  const fragment = document.createDocumentFragment();

  visibleSymptoms.forEach((symptom) => {
    const label = document.createElement("label");
    label.className = "symptom-option";

    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.name = "symptoms";
    checkbox.value = symptom.id;
    checkbox.checked = state.selected.has(symptom.id);

    checkbox.addEventListener("change", () => {
      if (checkbox.checked) {
        state.selected.add(symptom.id);
      } else {
        state.selected.delete(symptom.id);
      }
      updateSelectionCount();
    });

    const text = document.createElement("span");
    text.textContent = symptom.label;

    label.append(checkbox, text);
    fragment.append(label);
  });

  symptomList.append(fragment);
}

function setNotice(message, type = "warning") {
  notice.textContent = message;
  notice.classList.toggle("error", type === "error");
  notice.hidden = !message;
}

function clearResults() {
  results.hidden = true;
  results.innerHTML = "";
  emptyState.hidden = false;
  resultSummary.textContent = "No possible matches generated yet.";
  setNotice("");
}

function renderResults(payload) {
  results.innerHTML = "";

  payload.predictions.forEach((prediction, index) => {
    const row = document.createElement("article");
    row.className = "result-row";

    const topLine = document.createElement("div");
    topLine.className = "result-row__topline";

    const disease = document.createElement("div");
    disease.className = "result-row__disease";
    disease.textContent = `${index + 1}. ${prediction.disease}`;

    const probability = document.createElement("div");
    probability.className = "result-row__probability";
    probability.textContent = formatPercent(prediction.probability);

    const bar = document.createElement("div");
    bar.className = "probability-bar";
    bar.setAttribute("aria-hidden", "true");

    const barFill = document.createElement("span");
    barFill.style.width = `${Math.max(2, prediction.probability * 100)}%`;
    bar.append(barFill);

    topLine.append(disease, probability);
    row.append(topLine, bar);
    results.append(row);
  });

  const symptomLabels = payload.selectedSymptoms.map((symptom) => symptom.label);
  resultSummary.textContent = `Possible matches based on ${symptomLabels.join(", ")}.`;
  emptyState.hidden = true;
  results.hidden = false;

  if (payload.unknownSymptoms.length) {
    setNotice(`Ignored unknown symptoms: ${payload.unknownSymptoms.join(", ")}.`);
  } else {
    setNotice("");
  }
}

async function loadSymptoms() {
  const response = await fetch("/api/symptoms");
  if (!response.ok) {
    throw new Error("Unable to load symptoms.");
  }

  const payload = await response.json();
  state.symptoms = payload.symptoms;
  classCount.textContent = payload.classes.length;
  renderSymptoms();
}

async function submitPrediction(event) {
  event.preventDefault();
  setNotice("");

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        symptoms: [...state.selected],
        freeText: freeText.value,
      }),
    });

    const payload = await response.json();

    if (!response.ok) {
      clearResults();
      setNotice(payload.error || "Prediction failed.", "error");
      return;
    }

    renderResults(payload);
  } catch {
    clearResults();
    setNotice("Unable to reach the prediction server. Try again after the app reconnects.", "error");
  }
}

function clearForm() {
  state.selected.clear();
  form.reset();
  updateSelectionCount();
  renderSymptoms();
  clearResults();
}

function setupTilt() {
  if (motionQuery.matches || !finePointerQuery.matches) {
    return;
  }

  document.querySelectorAll("[data-tilt]").forEach((element) => {
    element.addEventListener("pointermove", (event) => {
      const rect = element.getBoundingClientRect();
      const x = (event.clientX - rect.left) / rect.width - 0.5;
      const y = (event.clientY - rect.top) / rect.height - 0.5;
      element.style.transform = `rotateX(${(-y * 3).toFixed(2)}deg) rotateY(${(x * 3).toFixed(2)}deg)`;
    });

    element.addEventListener("pointerleave", () => {
      element.style.transform = "";
    });
  });
}

symptomSearch.addEventListener("input", () => {
  renderSymptoms(symptomSearch.value);
});

form.addEventListener("submit", submitPrediction);
clearButton.addEventListener("click", clearForm);
themeToggle.addEventListener("click", () => {
  const currentTheme = document.documentElement.dataset.theme || "light";
  applyTheme(currentTheme === "dark" ? "light" : "dark");
});

applyTheme(getInitialTheme());
setupTilt();
loadSymptoms().catch((error) => {
  setNotice(error.message, "error");
});
