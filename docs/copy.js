"use strict";

const copyStatus = document.querySelector("[data-copy-status]");

for (const button of document.querySelectorAll("[data-copy]")) {
  const source = document.getElementById(button.dataset.copy);
  const label = button.textContent.trim();
  let resetTimer;

  button.addEventListener("click", async () => {
    clearTimeout(resetTimer);
    try {
      await navigator.clipboard.writeText(source.textContent);
      button.textContent = "Copied";
      copyStatus.textContent = "Commands copied.";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(source);
      const selection = getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = "Text selected";
      copyStatus.textContent = "Commands selected. Use the browser’s Copy command.";
    }
    resetTimer = setTimeout(() => { button.textContent = label; }, 2000);
  });
}
