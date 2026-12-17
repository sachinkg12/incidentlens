"use strict";

const replay = document.querySelector("#replay");
const timeline = replay.querySelector("#timeline");
const clock = replay.querySelector("#replay-clock");
const slider = replay.querySelector("#replay-position");
const playButton = replay.querySelector("#replay-play");
const playText = replay.querySelector("#play-text");
const playIcon = replay.querySelector("#play-icon");
const message = replay.querySelector("#replay-message");
const ruleButtons = [...replay.querySelectorAll("[data-rule]")];
const eventDots = [...timeline.querySelectorAll("[data-hour]")];
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
const cutoff = 12;
const eventHours = [0, 1, 3, 5, 6, cutoff];
const replayDuration = 9200;
const state = { hour: cutoff, rule: "followup", frame: null };

const tickets = {
  a: {
    outcome: replay.querySelector("#case-a-outcome"),
    selection: replay.querySelector("#case-a-selection"),
  },
  b: {
    outcome: replay.querySelector("#case-b-outcome"),
    selection: replay.querySelector("#case-b-selection"),
  },
};

function setText(node, value) {
  if (node.textContent !== value) node.textContent = value;
}

function showSelection(ticket, value) {
  const labels = { included: "Included", excluded: "Excluded", pending: "Pending" };
  ticket.selection.dataset.state = value;
  setText(ticket.selection, labels[value]);
}

function phaseText(hour, rule) {
  if (hour >= cutoff) {
    return rule === "followup"
      ? "Both outcomes are known by the cutoff. Follow-up selection uses both tickets."
      : "Only Ticket B has completed by the cutoff. This rule leaves Ticket A out.";
  }
  if (hour >= 6) return "Ticket A’s follow-up establishes that it missed the deadline.";
  if (hour >= 5) return "The deadline passes. Ticket A still needs outcome evidence.";
  if (hour >= 3) return "Ticket B completes before its deadline. Its outcome is known.";
  if (hour >= 1) return "The model predicts whether completion will be recorded by hour 5.";
  return "Two tickets enter the records. The model scores each at hour 1.";
}

function renderReplay(hour) {
  state.hour = Math.min(cutoff, Math.max(0, hour));
  const time = state.hour;
  timeline.style.setProperty("--playhead", (time / cutoff * 100) + "%");

  const minutes = Math.floor(time * 60 + 0.001);
  const hours = Math.floor(minutes / 60);
  const minute = minutes % 60;
  setText(clock, String(hours).padStart(2, "0") + ":" + String(minute).padStart(2, "0"));
  slider.value = time;
  slider.setAttribute("aria-valuetext", hours + " hours " + minute + " minutes");

  for (const dot of eventDots) {
    dot.classList.toggle("reached", time >= Number(dot.dataset.hour));
  }

  setText(tickets.a.outcome, time >= 6
    ? "Missed deadline · completes at 48 h"
    : "Outcome awaiting follow-up");
  setText(tickets.b.outcome, time >= 3
    ? "Completed before deadline"
    : "Completion yet to be recorded");
  const atCutoff = time >= cutoff;
  showSelection(tickets.a, atCutoff ? (state.rule === "followup" ? "included" : "excluded") : "pending");
  showSelection(tickets.b, atCutoff ? "included" : "pending");
  setText(message, phaseText(time, state.rule));
}

function updatePlayer() {
  const playing = state.frame !== null;
  setText(playIcon, playing ? "Ⅱ" : "▶");
  setText(playText, reducedMotion.matches ? "Next event" : playing ? "Pause" : state.hour >= cutoff ? "Replay" : "Play");
}

function stopReplay() {
  if (state.frame !== null) cancelAnimationFrame(state.frame);
  state.frame = null;
  updatePlayer();
}

function playReplay() {
  if (reducedMotion.matches) {
    const next = eventHours.find(hour => hour > state.hour);
    renderReplay(next ?? 0);
    return;
  }
  if (state.frame !== null) {
    stopReplay();
    return;
  }
  if (state.hour >= cutoff) renderReplay(0);

  const startHour = state.hour;
  let startTime;
  function tick(now) {
    startTime ??= now;
    const hour = startHour + (now - startTime) / replayDuration * cutoff;
    renderReplay(hour);
    if (state.hour >= cutoff) {
      state.frame = null;
      updatePlayer();
    } else {
      state.frame = requestAnimationFrame(tick);
    }
  }
  state.frame = requestAnimationFrame(tick);
  updatePlayer();
}

playButton.addEventListener("click", playReplay);
document.querySelector("#start-replay").addEventListener("click", () => {
  stopReplay();
  renderReplay(0);
  updatePlayer();
  if (!reducedMotion.matches) playReplay();
});
slider.addEventListener("input", () => {
  stopReplay();
  renderReplay(slider.valueAsNumber);
  updatePlayer();
});
for (const button of ruleButtons) {
  button.addEventListener("click", () => {
    state.rule = button.dataset.rule;
    for (const option of ruleButtons) {
      option.setAttribute("aria-pressed", String(option === button));
    }
    renderReplay(state.hour);
  });
}
reducedMotion.addEventListener("change", stopReplay);
renderReplay(cutoff);
updatePlayer();

// ServiceNow, final calendar block, 24-hour horizon.
// Source: reference_results/Figure3_A_final_calendar.csv.
// Keep full precision so the displayed gap comes from unrounded errors.
const history = {
  7: { raw: 0.21246627226627585, completed: 0.25665185564642445, followup: 0.22059071338475256 },
  14: { raw: 0.21246627226627585, completed: 0.2277719771737625, followup: 0.21398352330326487 },
  28: { raw: 0.21246627226627585, completed: 0.21491382318423846, followup: 0.21192611208253745 },
};
const seriesNames = {
  raw: "the original probabilities",
  completed: "completion-only calibration",
  followup: "follow-up calibration",
};
const windowButtons = [...document.querySelectorAll("[data-window]")];
const chartRows = [...document.querySelectorAll(".chart-row")].map(row => ({
  key: row.dataset.series,
  bar: row.querySelector(".bar"),
  value: row.querySelector("output"),
}));
const chartMaximum = 0.3;
const gapValue = document.querySelector("#gap-value");
const windowSummary = document.querySelector("#window-summary");

function showWindow(days) {
  const scores = history[days];
  for (const row of chartRows) {
    const score = scores[row.key];
    setText(row.value, score.toFixed(4));
    row.bar.style.setProperty("--width", score / chartMaximum * 100 + "%");
  }
  const gap = Math.abs(scores.completed - scores.followup);
  const best = Object.keys(scores).reduce((a, b) => scores[a] <= scores[b] ? a : b);
  setText(gapValue, gap.toFixed(4));
  setText(windowSummary, "At " + days + " days, " + seriesNames[best] + " had the lowest Brier score.");
  for (const button of windowButtons) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.window) === days));
  }
}

for (const button of windowButtons) {
  button.addEventListener("click", () => showWindow(Number(button.dataset.window)));
}
showWindow(7);
