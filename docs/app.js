/* =========================================================
   ForgeGuard 2.2 — Vanilla JavaScript interaction layer
   Phase 3: client-side prototype interactions
   ========================================================= */

"use strict";

document.addEventListener("DOMContentLoaded", function () {
  initializeReportFilters();
  initializeImagePreviews();
  initializePasswordConfirmation();
  initializeDemoForms();
  initializeDashboardWorkspace();
});

function normalizeValue(value) {
  return String(value || "")
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
}

function showFormFeedback(form, message, kind) {
  var feedback = form.nextElementSibling;

  if (!feedback || !feedback.matches("[data-form-feedback]")) {
    feedback = document.createElement("div");
    feedback.dataset.formFeedback = "true";
    feedback.className = "form-feedback";
    feedback.setAttribute("role", "status");
    feedback.setAttribute("aria-live", "polite");
    form.insertAdjacentElement("afterend", feedback);
  }

  feedback.className = "form-feedback form-feedback--" + (kind || "info");
  feedback.textContent = message;
}

/* Defect report search and filters */

function initializeReportFilters() {
  var page = document.querySelector(".page--reports");
  if (!page) return;

  var form = page.querySelector("main form");
  var tableBody = page.querySelector("table tbody");
  var searchInput = page.querySelector("#search-report");
  var statusSelect = page.querySelector("#filter-status");
  var severitySelect = page.querySelector("#filter-severity");

  if (!form || !tableBody || !searchInput || !statusSelect || !severitySelect) return;

  var originalRows = Array.from(tableBody.querySelectorAll("tr"));
  var summary = document.createElement("p");
  summary.className = "filter-summary";
  summary.setAttribute("role", "status");
  summary.setAttribute("aria-live", "polite");
  form.insertAdjacentElement("afterend", summary);

  var emptyRow = null;

  function applyFilters() {
    var query = searchInput.value.trim().toLowerCase();
    var selectedStatus = normalizeValue(statusSelect.value);
    var selectedSeverity = normalizeValue(severitySelect.value);
    var visibleCount = 0;

    if (emptyRow) {
      emptyRow.remove();
      emptyRow = null;
    }

    originalRows.forEach(function (row) {
      var rowText = row.textContent.toLowerCase();
      var severity = normalizeValue(row.cells[5] ? row.cells[5].textContent : "");
      var status = normalizeValue(row.cells[6] ? row.cells[6].textContent : "");

      var matchesQuery = !query || rowText.includes(query);
      var matchesStatus = !selectedStatus || status === selectedStatus;
      var matchesSeverity = !selectedSeverity || severity === selectedSeverity;
      var isVisible = matchesQuery && matchesStatus && matchesSeverity;

      row.hidden = !isVisible;
      if (isVisible) visibleCount += 1;
    });

    if (visibleCount === 0) {
      emptyRow = document.createElement("tr");
      var cell = document.createElement("td");
      cell.colSpan = 7;
      cell.className = "empty-state-cell";
      cell.textContent = "No sample reports match these filters. Try a different search or clear the filters.";
      emptyRow.appendChild(cell);
      tableBody.appendChild(emptyRow);
    }

    summary.textContent = "Showing " + visibleCount + " of " + originalRows.length + " sample reports";
  }

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    applyFilters();
  });

  searchInput.addEventListener("input", applyFilters);
  statusSelect.addEventListener("change", applyFilters);
  severitySelect.addEventListener("change", applyFilters);

  var clearLink = form.querySelector("[data-clear-filters]");
  if (clearLink) {
    clearLink.addEventListener("click", function (event) {
      event.preventDefault();
      form.reset();
      applyFilters();
      searchInput.focus();
    });
  }

  applyFilters();
}

/* Image upload checks and local previews */

function initializeImagePreviews() {
  var fileInput = document.querySelector("#defect-images");
  if (!fileInput) return;

  var uploadField = fileInput.closest("p");
  if (!uploadField) return;

  var previewRegion = document.createElement("div");
  previewRegion.className = "upload-preview";
  previewRegion.setAttribute("aria-live", "polite");
  previewRegion.setAttribute("aria-label", "Selected image previews");
  uploadField.insertAdjacentElement("afterend", previewRegion);

  var helper = document.createElement("p");
  helper.className = "upload-helper";
  helper.textContent = "Client-side demo limits: up to 5 images, 5 MB per image. Accepted: PNG, JPEG, WebP.";
  previewRegion.appendChild(helper);

  var previewGrid = document.createElement("div");
  previewGrid.className = "upload-preview-grid";
  previewRegion.appendChild(previewGrid);

  var allowedTypes = new Set(["image/png", "image/jpeg", "image/webp"]);
  var maxFiles = 5;
  var maxFileSize = 5 * 1024 * 1024;
  var objectUrls = [];

  function clearObjectUrls() {
    objectUrls.forEach(function (url) {
      URL.revokeObjectURL(url);
    });
    objectUrls = [];
  }

  function showUploadMessage(message, kind) {
    var messageNode = previewRegion.querySelector(".upload-message");
    if (!messageNode) {
      messageNode = document.createElement("p");
      messageNode.className = "upload-message";
      messageNode.setAttribute("role", "status");
      previewRegion.insertBefore(messageNode, previewGrid);
    }
    messageNode.className = "upload-message upload-message--" + (kind || "info");
    messageNode.textContent = message;
  }

  function clearUploadMessage() {
    var messageNode = previewRegion.querySelector(".upload-message");
    if (messageNode) messageNode.remove();
  }

  fileInput.addEventListener("change", function () {
    clearObjectUrls();
    previewGrid.replaceChildren();
    clearUploadMessage();

    var files = Array.from(fileInput.files || []);
    if (files.length === 0) return;

    if (files.length > maxFiles) {
      fileInput.value = "";
      showUploadMessage("Choose no more than " + maxFiles + " images. Your selection was cleared.", "error");
      return;
    }

    var invalidFile = files.find(function (file) {
      return !allowedTypes.has(file.type);
    });
    if (invalidFile) {
      fileInput.value = "";
      showUploadMessage(invalidFile.name + " is not a supported image type. Choose PNG, JPEG, or WebP files.", "error");
      return;
    }

    var oversizedFile = files.find(function (file) {
      return file.size > maxFileSize;
    });
    if (oversizedFile) {
      fileInput.value = "";
      showUploadMessage(oversizedFile.name + " exceeds the 5 MB per-image demo limit. Your selection was cleared.", "error");
      return;
    }

    files.forEach(function (file) {
      var objectUrl = URL.createObjectURL(file);
      objectUrls.push(objectUrl);

      var card = document.createElement("figure");
      card.className = "upload-preview-card";

      var image = document.createElement("img");
      image.src = objectUrl;
      image.alt = "Preview of " + file.name;

      var caption = document.createElement("figcaption");
      var fileName = document.createElement("strong");
      fileName.textContent = file.name;

      var fileSize = document.createElement("span");
      fileSize.textContent = (file.size / (1024 * 1024)).toFixed(2) + " MB";

      caption.append(fileName, fileSize);
      card.append(image, caption);
      previewGrid.appendChild(card);
    });

    showUploadMessage(
      files.length + " image" + (files.length === 1 ? "" : "s") + " ready for this local preview. Files have not been uploaded.",
      "success"
    );
  });

  window.addEventListener("beforeunload", clearObjectUrls, { once: true });
}

/* Registration password confirmation */

function initializePasswordConfirmation() {
  var password = document.querySelector("#new-password");
  var confirmation = document.querySelector("#confirm-password");

  if (!password || !confirmation) return;

  function validatePasswordMatch() {
    var hasConfirmation = confirmation.value.length > 0;
    var matches = password.value === confirmation.value;

    confirmation.setCustomValidity(
      hasConfirmation && !matches ? "The passwords do not match." : ""
    );

    if (hasConfirmation && !matches) {
      confirmation.setAttribute("aria-invalid", "true");
    } else {
      confirmation.removeAttribute("aria-invalid");
    }
  }

  password.addEventListener("input", validatePasswordMatch);
  confirmation.addEventListener("input", validatePasswordMatch);
  confirmation.addEventListener("blur", validatePasswordMatch);
}

/* Demo-only form handling */

function initializeDemoForms() {
  var forms = document.querySelectorAll("[data-demo-form]");

  forms.forEach(function (form) {
    form.addEventListener("submit", function (event) {
      // Native browser validation runs before the submit event.
      event.preventDefault();

      var messages = {
        report: "Validation passed. This prototype does not save the report or upload images yet.",
        login: "Form validation passed. Authentication is not connected, and no credentials were sent or stored.",
        register: "Form validation passed. Registration is not connected, and no employee account was created."
      };

      var message = messages[form.dataset.demoForm];
      if (message) showFormFeedback(form, message, "info");
    });
  });
}


/* Dashboard workspace: responsive menu, chart modes, and recent-row search */

function initializeDashboardWorkspace() {
  var page = document.querySelector(".page--dashboard");
  if (!page) return;

  initializeSidebarToggle(page);
  initializeChartModes(page);
  initializeDashboardTableSearch(page);
}

function initializeSidebarToggle(page) {
  var toggle = page.querySelector("[data-sidebar-toggle]");
  var navigation = page.querySelector("#workspace-navigation");
  if (!toggle || !navigation || !window.matchMedia) return;

  var compactLayout = window.matchMedia("(max-width: 820px)");

  function syncLayout() {
    var isCompact = compactLayout.matches;
    toggle.hidden = !isCompact;
    toggle.setAttribute("aria-expanded", String(!isCompact));
    navigation.hidden = isCompact;
  }

  toggle.addEventListener("click", function () {
    var isExpanded = toggle.getAttribute("aria-expanded") === "true";
    toggle.setAttribute("aria-expanded", String(!isExpanded));
    navigation.hidden = isExpanded;
  });

  syncLayout();

  if (typeof compactLayout.addEventListener === "function") {
    compactLayout.addEventListener("change", syncLayout);
  } else if (typeof compactLayout.addListener === "function") {
    compactLayout.addListener(syncLayout);
  }
}

function initializeChartModes(page) {
  var panels = [
    page.querySelector(".category-panel"),
    page.querySelector(".severity-panel")
  ].filter(Boolean);

  panels.forEach(function (panel) {
    var chart = panel.querySelector("[data-chart-total]");
    var buttons = Array.from(panel.querySelectorAll("[data-chart-mode]"));
    if (!chart || buttons.length === 0) return;

    var total = Number(chart.dataset.chartTotal) || 1;

    function updateMode(mode) {
      var values = Array.from(panel.querySelectorAll("[data-chart-count]"));
      var numericValues = values.map(function (element) {
        return Number(element.dataset.chartCount) || 0;
      });
      var maximum = Math.max.apply(null, numericValues.concat([1]));

      values.forEach(function (element) {
        var count = Number(element.dataset.chartCount) || 0;
        var isBar = element.classList.contains("bar-fill");
        var isSegment = element.classList.contains("severity-segment");

        if (isBar) {
          var width = mode === "share" ? (count / total) * 100 : (count / maximum) * 100;
          element.style.width = width.toFixed(1) + "%";
        } else if (isSegment) {
          element.style.width = ((count / total) * 100).toFixed(1) + "%";
        } else {
          element.textContent = mode === "share"
            ? ((count / total) * 100).toFixed(1) + "%"
            : String(count);
        }
      });

      buttons.forEach(function (button) {
        button.setAttribute("aria-pressed", String(button.dataset.chartMode === mode));
      });

      if (chart.classList.contains("category-chart")) {
        chart.setAttribute(
          "aria-label",
          "Illustrative defect category " + (mode === "share" ? "shares" : "counts") +
          " out of " + total + " sample reports."
        );
      } else {
        chart.setAttribute(
          "aria-label",
          "Illustrative severity distribution shown as " +
          (mode === "share" ? "percentages" : "counts") +
          " of " + total + " sample reports."
        );
      }
    }

    buttons.forEach(function (button) {
      button.addEventListener("click", function () {
        updateMode(button.dataset.chartMode);
      });
    });

    var selectedButton = buttons.find(function (button) {
      return button.getAttribute("aria-pressed") === "true";
    });
    updateMode(selectedButton ? selectedButton.dataset.chartMode : "count");
  });
}

function initializeDashboardTableSearch(page) {
  var searchInput = page.querySelector("#dashboard-report-search");
  var countLabel = page.querySelector("#dashboard-report-count");
  var tableBody = page.querySelector(".dashboard-table tbody");
  if (!searchInput || !countLabel || !tableBody) return;

  var rows = Array.from(tableBody.querySelectorAll("tr"));
  var emptyRow = null;

  function updateRows() {
    var query = searchInput.value.trim().toLowerCase();
    var visible = 0;

    if (emptyRow) {
      emptyRow.remove();
      emptyRow = null;
    }

    rows.forEach(function (row) {
      var matches = !query || row.textContent.toLowerCase().includes(query);
      row.hidden = !matches;
      if (matches) visible += 1;
    });

    if (visible === 0) {
      emptyRow = document.createElement("tr");
      var cell = document.createElement("td");
      cell.colSpan = 6;
      cell.className = "empty-state-cell";
      cell.textContent = "No recent sample reports match this search.";
      emptyRow.appendChild(cell);
      tableBody.appendChild(emptyRow);
    }

    countLabel.textContent = "Showing " + visible + " of " + rows.length + " sample reports";
  }

  searchInput.addEventListener("input", updateRows);
  updateRows();
}
