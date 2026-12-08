// app/lib/figures.ts — figure matching, ported verbatim from
// src/pdf_parser.py (find_relevant_figures + SYNONYM_MAP) in
// anubhav9369/Research-Paper-QA. Runs in the browser because figures
// live in browser state (as the original kept them in Streamlit
// session state). Scoring: direct caption match = 3, synonym match = 1,
// substring/partial match = 1. Returns top 2 with score > 0.

export interface Figure {
  fig_number: string;
  fig_label: string;
  caption: string;
  image_base64: string;
  page: number;
}

export const SYNONYM_MAP: Record<string, string[]> = {
  architecture: ["architecture", "network", "model", "structure", "framework", "pipeline", "layer", "gcnn", "qgnn", "hybrid"],
  methodology: ["architecture", "network", "framework", "pipeline", "methodology", "proposed", "method", "approach", "model", "structure"],
  proposed: ["architecture", "hybrid", "network", "proposed", "framework", "qgnn", "quantum"],
  method: ["architecture", "framework", "pipeline", "network", "method", "model"],
  results: ["accuracy", "loss", "confusion", "matrix", "performance", "results", "comparison"],
  accuracy: ["accuracy", "loss", "performance", "results", "training", "validation"],
  loss: ["loss", "accuracy", "training", "validation", "results"],
  confusion: ["confusion", "matrix", "classification"],
  performance: ["accuracy", "loss", "confusion", "matrix", "performance", "table"],
  comparison: ["accuracy", "loss", "performance", "comparison", "classical", "quantum"],
  algorithm: ["algorithm", "circuit", "encoding", "quantum", "qgnn"],
  circuit: ["circuit", "quantum", "encoding", "qubit"],
  quantum: ["quantum", "circuit", "encoding", "qgnn", "qubit"],
  encoding: ["encoding", "circuit", "data", "quantum"],
  dataset: ["dataset", "class", "distribution", "tumor", "brain"],
  data: ["dataset", "class", "distribution", "brain", "image", "tumor", "preprocessing"],
  preprocessing: ["brain", "tumor", "image", "normalized", "resized", "original"],
  brain: ["brain", "tumor", "mri", "image", "classification"],
  tumor: ["tumor", "brain", "mri", "classification", "image"],
  classification: ["classification", "tumor", "brain", "confusion", "matrix"],
  training: ["training", "accuracy", "loss", "validation"],
  validation: ["validation", "accuracy", "loss", "training"],
  graph: ["architecture", "network", "gcnn", "qgnn", "graph"],
  node: ["architecture", "network", "gcnn", "qgnn"],
  embedding: ["encoding", "circuit", "quantum", "embedding"],
};

const STOP_WORDS = new Set([
  "what", "is", "the", "a", "an", "of", "in", "for", "how",
  "does", "do", "this", "that", "explain", "show", "me", "tell",
  "about", "describe", "paper", "used", "and", "or", "are",
  "was", "were", "it", "its", "by", "with", "from", "to", "on",
]);

export function findRelevantFigures(
  question: string,
  figures: Figure[],
  topK = 2
): Figure[] {
  if (!figures.length) return [];

  const questionLower = question.toLowerCase();
  let questionWords = new Set(
    questionLower.replace(/[^\w\s]/g, "").split(/\s+/).filter(Boolean)
  );
  questionWords = new Set([...questionWords].filter((w) => !STOP_WORDS.has(w)));
  if (!questionWords.size) return [];

  // Expand keywords using synonyms
  const expandedWords = new Set(questionWords);
  for (const word of questionWords) {
    const syns = SYNONYM_MAP[word];
    if (syns) syns.forEach((s) => expandedWords.add(s));
  }

  const scored: [number, Figure][] = [];
  for (const fig of figures) {
    const captionLower = (fig.caption || "").toLowerCase();

    // Score: direct caption match (weight 3) + synonym match (weight 1)
    let totalScore = 0;
    for (const word of questionWords) {
      if (captionLower.includes(word)) totalScore += 3;
    }
    for (const word of expandedWords) {
      if (captionLower.includes(word)) totalScore += 1;
    }

    // Partial match — check if any question word is a substring of caption words
    const captionWords = captionLower.split(/\s+/).filter((w) => w.length > 3);
    for (const qw of questionWords) {
      if (captionWords.some((cw) => cw.includes(qw) || qw.includes(cw))) {
        totalScore += 1;
      }
    }

    if (totalScore > 0) scored.push([totalScore, fig]);
  }

  scored.sort((a, b) => b[0] - a[0]);
  return scored.slice(0, topK).map(([, fig]) => fig);
}
