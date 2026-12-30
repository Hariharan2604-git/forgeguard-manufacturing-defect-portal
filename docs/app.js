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
  initializeVisionInspection();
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


/* =========================================================
   ForgeGuard Vision QC — webcam capture and AI API client
   ========================================================= */

function initializeVisionInspection() {
  var page = document.querySelector(".page--vision");
  if (!page) return;

  var video = page.querySelector("#camera-video");
  var canvas = page.querySelector("#inspection-canvas");
  var placeholder = page.querySelector("#camera-placeholder");
  var startButton = page.querySelector("#start-camera");
  var stopButton = page.querySelector("#stop-camera");
  var inspectButton = page.querySelector("#capture-inspect");
  var liveScanButton = page.querySelector("#toggle-live-scan");
  var imageInput = page.querySelector("#vision-image-upload");
  var apiInput = page.querySelector("#vision-api-url");
  var checkButton = page.querySelector("#check-ai-service");
  var componentSelect = page.querySelector("#component-category");
  var liveIndicator = page.querySelector("#camera-live-indicator");
  var cameraResolution = page.querySelector("#camera-resolution");
  var sidebarCameraState = page.querySelector("#camera-sidebar-state");
  var resultBox = page.querySelector("#vision-result");
  var resultTitle = page.querySelector("#vision-result-title");
  var resultMessage = page.querySelector("#vision-result-message");
  var detectionCount = page.querySelector("#detection-count");
  var detectionList = page.querySelector("#detection-list");
  var detectionsEmpty = page.querySelector("#detections-empty");
  var historyTable = page.querySelector("#vision-history-table");
  var historyBody = page.querySelector("#vision-history-body");
  var historyEmpty = page.querySelector("#history-empty");

  if (!video || !canvas || !startButton || !inspectButton || !apiInput) return;

  var mediaStream = null;
  var lastCapturedBlob = null;
  var sessionCounts = { PASS: 0, REVIEW: 0, REJECT: 0 };
  var sessionHistory = [];
  var activeRequest = false;
  var liveScanTimer = null;
  var isLiveScanning = false;

  function setResult(title, message, kind) {
    resultBox.className = "vision-result-box" + (kind ? " is-" + kind : "");
    resultTitle.textContent = title;
    resultMessage.textContent = message;
  }

  function setCameraState(isLive, message) {
    liveIndicator.classList.toggle("is-live", isLive);
    liveIndicator.innerHTML = isLive ? "<i></i> CAMERA LIVE" : "<i></i> CAMERA OFFLINE";
    sidebarCameraState.textContent = message || (isLive ? "Camera active" : "Camera offline");
  }

  function getApiBase() {
    var value = apiInput.value.trim().replace(/\/+$/, "");
    if (!value) throw new Error("Enter the base URL of your ForgeGuard inference API.");
    var parsed;
    try {
      parsed = new URL(value);
    } catch (error) {
      throw new Error("The inference API URL is not valid.");
    }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
      throw new Error("The inference API must use HTTP or HTTPS.");
    }
    return value;
  }

  function updateSessionMetrics() {
    page.querySelector("#vision-pass-count").textContent = String(sessionCounts.PASS);
    page.querySelector("#vision-review-count").textContent = String(sessionCounts.REVIEW);
    page.querySelector("#vision-reject-count").textContent = String(sessionCounts.REJECT);
  }

  function setModelState(label, detail, isReady) {
    page.querySelector("#vision-model-state").textContent = label;
    page.querySelector("#vision-model-detail").textContent = detail;
    page.querySelector("#model-config-status").textContent = isReady ? "Loaded" : label;
  }

  function clearDetections() {
    detectionList.replaceChildren();
    detectionCount.textContent = "0";
    detectionsEmpty.hidden = false;
    canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
  }

  function formatPercent(fraction) {
    return (Number(fraction || 0) * 100).toFixed(2) + "%";
  }

  async function drawSemanticMask(imageBlob, payload) {
    var context = canvas.getContext("2d");
    if (!context) throw new Error("This browser cannot render the inspection canvas.");
    if (!payload.mask_png_base64) throw new Error("The semantic API response did not include an anomaly mask.");

    var imageBitmap = await createImageBitmap(imageBlob);
    canvas.width = imageBitmap.width;
    canvas.height = imageBitmap.height;
    context.drawImage(imageBitmap, 0, 0, canvas.width, canvas.height);

    var binaryBytes = Uint8Array.from(atob(payload.mask_png_base64), function (character) {
      return character.charCodeAt(0);
    });
    var maskBlob = new Blob([binaryBytes], { type: "image/png" });
    var maskBitmap = await createImageBitmap(maskBlob);

    var maskCanvas = document.createElement("canvas");
    maskCanvas.width = canvas.width;
    maskCanvas.height = canvas.height;
    var maskContext = maskCanvas.getContext("2d", { willReadFrequently: true });
    maskContext.drawImage(maskBitmap, 0, 0, canvas.width, canvas.height);
    var maskPixels = maskContext.getImageData(0, 0, canvas.width, canvas.height).data;

    var overlayCanvas = document.createElement("canvas");
    overlayCanvas.width = canvas.width;
    overlayCanvas.height = canvas.height;
    var overlayContext = overlayCanvas.getContext("2d");
    var overlay = overlayContext.createImageData(canvas.width, canvas.height);

    for (var pixel = 0; pixel < maskPixels.length; pixel += 4) {
      if (maskPixels[pixel] > 0) {
        overlay.data[pixel] = 255;
        overlay.data[pixel + 1] = 55;
        overlay.data[pixel + 2] = 70;
        overlay.data[pixel + 3] = 112;
      }
    }

    overlayContext.putImageData(overlay, 0, 0);
    context.drawImage(overlayCanvas, 0, 0);

    var regions = Array.isArray(payload.regions) ? payload.regions : [];
    regions.forEach(function (region) {
      var box = region.box || {};
      var x1 = Number(box.x1);
      var y1 = Number(box.y1);
      var x2 = Number(box.x2);
      var y2 = Number(box.y2);
      if (![x1, y1, x2, y2].every(Number.isFinite)) return;

      context.strokeStyle = "#ffcf70";
      context.lineWidth = Math.max(2, canvas.width / 500);
      context.strokeRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));

      var label = "REGION " + region.region_id + " · " + formatPercent(region.image_fraction);
      var fontSize = Math.max(11, canvas.width / 90);
      context.font = "700 " + fontSize + "px Arial";
      var labelWidth = context.measureText(label).width + 12;
      var labelY = Math.max(fontSize + 4, y1);
      context.fillStyle = "#ffcf70";
      context.fillRect(x1, labelY - fontSize - 6, labelWidth, fontSize + 8);
      context.fillStyle = "#17202a";
      context.fillText(label, x1 + 6, labelY - 2);
    });

    imageBitmap.close();
    maskBitmap.close();
    video.hidden = true;
    canvas.hidden = false;
    placeholder.hidden = true;
    cameraResolution.textContent = canvas.width + " × " + canvas.height + " · SEMANTIC MASK";
  }

  function renderDetectionList(regions, anomalyFraction) {
    detectionList.replaceChildren();
    detectionCount.textContent = String(regions.length);
    detectionsEmpty.hidden = regions.length > 0;

    if (regions.length === 0) {
      detectionsEmpty.querySelector("strong").textContent = "No separate regions above the display filter";
      detectionsEmpty.querySelector("p").textContent =
        "The full pixel-level mask and total anomaly coverage remain available on the inspected frame.";
      return;
    }

    regions.forEach(function (region) {
      var item = document.createElement("li");
      item.className = "vision-detection-item";

      var label = document.createElement("strong");
      label.textContent = "Anomaly region " + region.region_id;

      var coverage = document.createElement("span");
      coverage.textContent = formatPercent(region.image_fraction);

      var box = region.box || {};
      var detail = document.createElement("small");
      detail.textContent =
        Number(region.pixel_count || 0).toLocaleString() + " mask pixels · bounds [" +
        [box.x1, box.y1, box.x2, box.y2].map(function (value) {
          return Number.isFinite(Number(value)) ? Math.round(Number(value)) : "—";
        }).join(", ") + "]";

      item.append(label, coverage, detail);
      detectionList.appendChild(item);
    });
  }

  function addHistoryRecord(response, componentCategory) {
    var now = new Date();
    var verdict = String(response.verdict || "REVIEW").toUpperCase();
    var regions = Array.isArray(response.regions) ? response.regions : [];

    if (Object.prototype.hasOwnProperty.call(sessionCounts, verdict)) {
      sessionCounts[verdict] += 1;
      updateSessionMetrics();
    }

    var record = {
      time: now.toLocaleTimeString(),
      component: componentCategory.replace(/_/g, " "),
      verdict: verdict,
      defects: regions.length
        ? regions.length + " region(s)"
        : "No region above display filter",
      score: formatPercent(response.anomaly_area_fraction)
    };

    sessionHistory.unshift(record);
    sessionHistory = sessionHistory.slice(0, 12);
    historyBody.replaceChildren();

    sessionHistory.forEach(function (entry) {
      var row = document.createElement("tr");
      [entry.time, entry.component, entry.verdict, entry.defects, entry.score].forEach(function (value, index) {
        var cell = document.createElement("td");
        cell.textContent = value;
        if (index === 2) cell.className = "history-verdict history-verdict--" + entry.verdict.toLowerCase();
        row.appendChild(cell);
      });
      historyBody.appendChild(row);
    });

    historyEmpty.hidden = sessionHistory.length > 0;
    historyTable.hidden = sessionHistory.length === 0;
  }

  async function checkService() {
    var base;
    try {
      base = getApiBase();
    } catch (error) {
      setResult("API configuration required", error.message, "error");
      return false;
    }

    checkButton.disabled = true;
    checkButton.textContent = "Checking…";
    setModelState("CHECKING", "Connecting to local API", false);

    try {
      var response = await fetch(base + "/api/v1/health", {
        method: "GET",
        headers: { "Accept": "application/json" }
      });
      var payload = await response.json().catch(function () { return {}; });

      if (!response.ok) {
        throw new Error(payload.detail || "The inference service returned HTTP " + response.status + ".");
      }

      if (payload.model_loaded && payload.model_task !== "semantic") {
        setModelState("WRONG TASK", "A semantic segmentation checkpoint is required", false);
        setResult("Incompatible model", "The API has a model loaded, but it is not a semantic segmentation model. Install forgeguard-semantic-best.pt and restart FastAPI.", "error");
        return false;
      }

      if (payload.model_loaded) {
        setModelState("READY", payload.model_name || "Semantic model loaded", true);
        var readinessMessage = payload.decision_thresholds_configured
          ? "Semantic model connected. Pixel masks and connected anomaly regions are available; configured disposition thresholds still require human review."
          : "Semantic model connected. Pixel masks are available. PASS/REJECT thresholds are not calibrated, so inspection verdicts will remain REVIEW.";
        setResult("Semantic AI service connected", readinessMessage, "pass");
        return true;
      }

      setModelState("NO MODEL", "API is online; semantic weights are missing", false);
      setResult("AI model not installed", payload.message || "The API is online but has no trained model weights. Add the evaluated ForgeGuard model file before inspecting components.", "error");
      return false;
    } catch (error) {
      setModelState("OFFLINE", "Start the FastAPI service", false);
      setResult("Cannot reach inference API", error.message + " Start the API locally and allow the browser origin in CORS settings.", "error");
      return false;
    } finally {
      checkButton.disabled = false;
      checkButton.textContent = "Check service";
    }
  }

  async function inspectBlob(blob, filename, source) {
    if (activeRequest) return;
    activeRequest = true;
    inspectButton.disabled = true;
    setResult("Segmenting inspection frame", "Sending the image to the configured ForgeGuard semantic segmentation API…", "");

    try {
      var base = getApiBase();
      var formData = new FormData();
      formData.append("file", blob, filename || "forgeguard-inspection.jpg");
      formData.append("component_category", componentSelect.value);
      formData.append("station", "station-01");

      var response = await fetch(base + "/api/v1/inspect", {
        method: "POST",
        body: formData
      });
      var payload = await response.json().catch(function () { return {}; });

      if (!response.ok) {
        throw new Error(payload.detail || "Inspection request failed with HTTP " + response.status + ".");
      }

      var regions = Array.isArray(payload.regions) ? payload.regions : [];
      var verdict = String(payload.verdict || "REVIEW").toUpperCase();

      await drawSemanticMask(blob, payload);
      renderDetectionList(regions, payload.anomaly_area_fraction);
      addHistoryRecord(payload, componentSelect.value);

      var areaText = " Predicted anomaly coverage: " + formatPercent(payload.anomaly_area_fraction) + ".";
      var messages = {
        PASS: "Predicted anomaly coverage is at or below the configured validation threshold. A quality inspector must still confirm the component.",
        REVIEW: payload.decision_thresholds_configured
          ? "The predicted anomaly coverage requires human verification."
          : "Pixel-level anomaly segmentation completed. Disposition thresholds are not calibrated, so the result is intentionally marked for human review.",
        REJECT: "Predicted anomaly coverage exceeds the configured validation threshold. A quality inspector must confirm the disposition."
      };

      var kind = verdict === "PASS" ? "pass" : verdict === "REJECT" ? "reject" : "review";
      setResult(verdict + " · Segmentation complete", (messages[verdict] || "Review the semantic mask with a quality inspector.") + areaText, kind);
      setModelState("READY", payload.model_version || "Semantic model loaded", true);
      cameraResolution.textContent = source === "camera"
        ? canvas.width + " × " + canvas.height + " · CAMERA MASK"
        : canvas.width + " × " + canvas.height + " · UPLOADED IMAGE MASK";
    } catch (error) {
      var detail = error.message || "Unknown inference error.";
      if (detail.indexOf("Failed to fetch") >= 0 || detail.indexOf("NetworkError") >= 0) {
        detail = "Could not reach the API. Confirm it is running at the configured URL and that CORS allows this website.";
      }
      setResult("Inspection unavailable", detail, "error");
      if (isLiveScanning) stopLiveScan();
    } finally {
      activeRequest = false;
      inspectButton.disabled = !mediaStream;
    }
  }

  async function captureAndInspect() {
    if (activeRequest) return;
    if (!mediaStream || video.readyState < 2) {
      setResult("Camera not ready", "Start the camera and wait until a video frame is available.", "error");
      return;
    }

    var width = video.videoWidth;
    var height = video.videoHeight;
    if (!width || !height) {
      setResult("No camera frame", "The browser has not received a usable camera frame yet.", "error");
      return;
    }

    var frameCanvas = document.createElement("canvas");
    frameCanvas.width = width;
    frameCanvas.height = height;
    var context = frameCanvas.getContext("2d");
    context.drawImage(video, 0, 0, width, height);

    lastCapturedBlob = await new Promise(function (resolve) {
      frameCanvas.toBlob(resolve, "image/jpeg", 0.9);
    });

    if (!lastCapturedBlob) {
      setResult("Capture failed", "The browser could not encode the camera frame.", "error");
      return;
    }

    await inspectBlob(lastCapturedBlob, "camera-frame.jpg", "camera");
  }

  async function startCamera() {
    if (!window.isSecureContext) {
      setResult("Secure connection required", "Camera access requires HTTPS or localhost. Open the GitHub Pages HTTPS site or run the project on localhost.", "error");
      return;
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setResult("Camera API unavailable", "This browser does not expose the camera API. Use a current browser on HTTPS or localhost.", "error");
      return;
    }

    startButton.disabled = true;
    startButton.textContent = "Requesting camera…";

    try {
      if (mediaStream) stopCamera();
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280 },
          height: { ideal: 720 }
        }
      });

      video.srcObject = mediaStream;
      video.hidden = false;
      canvas.hidden = true;
      placeholder.hidden = true;
      await video.play();

      video.addEventListener("loadedmetadata", function () {
        cameraResolution.textContent = video.videoWidth + " × " + video.videoHeight;
      }, { once: true });

      setCameraState(true, "Camera active");
      liveIndicator.classList.add("is-live");
      inspectButton.disabled = false;
      stopButton.disabled = false;
      setResult("Camera connected", "Place one component in the frame, avoid glare, and capture an inspection image.", "");
    } catch (error) {
      mediaStream = null;
      var message = error.name === "NotAllowedError"
        ? "Camera permission was denied. Allow camera access for this site in your browser settings."
        : error.name === "NotFoundError"
          ? "No camera device was found. Connect a webcam or use the image-upload option."
          : error.name === "NotReadableError"
            ? "The camera is busy in another application. Close other camera apps and try again."
            : error.message || "The browser could not start the camera.";
      setResult("Camera unavailable", message, "error");
      setCameraState(false, "Camera unavailable");
    } finally {
      startButton.disabled = false;
      startButton.innerHTML = "<span>▶</span> Start camera";
    }
  }

  function stopLiveScan() {
    if (liveScanTimer !== null) {
      window.clearInterval(liveScanTimer);
      liveScanTimer = null;
    }
    isLiveScanning = false;
    if (liveScanButton) {
      liveScanButton.innerHTML = "<span>◉</span> Start live scan";
      liveScanButton.classList.remove("is-scanning");
    }
  }

  async function startLiveScan() {
    if (!mediaStream) {
      await startCamera();
    }
    if (!mediaStream) return;

    // Never start a repeated request loop unless the API confirms a model is loaded.
    var ready = await checkService();
    if (!ready) return;

    isLiveScanning = true;
    liveScanButton.innerHTML = "<span>■</span> Stop live scan";
    liveScanButton.classList.add("is-scanning");
    setResult("Live scan active", "ForgeGuard is submitting one camera frame approximately every 2.5 seconds. Review every result with a quality inspector.", "");
    captureAndInspect();
    liveScanTimer = window.setInterval(function () {
      if (!activeRequest && mediaStream && isLiveScanning) captureAndInspect();
    }, 2500);
  }

  function stopCamera() {
    stopLiveScan();
    if (mediaStream) {
      mediaStream.getTracks().forEach(function (track) {
        track.stop();
      });
    }
    mediaStream = null;
    video.srcObject = null;
    video.hidden = true;
    inspectButton.disabled = true;
    stopButton.disabled = true;
    startButton.disabled = false;
    startButton.innerHTML = "<span>▶</span> Start camera";
    setCameraState(false, "Camera offline");
    cameraResolution.textContent = "NO VIDEO SIGNAL";
    if (!lastCapturedBlob) placeholder.hidden = false;
  }

  async function inspectUploadedImage(file) {
    if (!file) return;

    var acceptedTypes = ["image/jpeg", "image/png", "image/webp"];
    if (!acceptedTypes.includes(file.type)) {
      setResult("Unsupported image", "Choose a PNG, JPEG or WebP image.", "error");
      imageInput.value = "";
      return;
    }
    if (file.size > 8 * 1024 * 1024) {
      setResult("Image too large", "Choose an image smaller than 8 MB.", "error");
      imageInput.value = "";
      return;
    }

    try {
      var bitmap = await createImageBitmap(file);
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      canvas.getContext("2d").drawImage(bitmap, 0, 0);
      bitmap.close();

      video.hidden = true;
      canvas.hidden = false;
      placeholder.hidden = true;
      lastCapturedBlob = file;
      cameraResolution.textContent = canvas.width + " × " + canvas.height + " · UPLOADED IMAGE";
      await inspectBlob(file, file.name, "upload");
    } catch (error) {
      setResult("Image could not be opened", error.message || "Choose another image file.", "error");
    } finally {
      imageInput.value = "";
    }
  }

  startButton.addEventListener("click", startCamera);
  stopButton.addEventListener("click", stopCamera);
  inspectButton.addEventListener("click", captureAndInspect);
  imageInput.addEventListener("change", function () {
    inspectUploadedImage(imageInput.files && imageInput.files[0]);
  });
  checkButton.addEventListener("click", checkService);
  if (liveScanButton) {
    liveScanButton.addEventListener("click", function () {
      if (isLiveScanning) stopLiveScan();
      else startLiveScan();
    });
  }

  page.querySelector("#clear-vision-history").addEventListener("click", function () {
    sessionHistory = [];
    sessionCounts = { PASS: 0, REVIEW: 0, REJECT: 0 };
    updateSessionMetrics();
    historyBody.replaceChildren();
    historyTable.hidden = true;
    historyEmpty.hidden = false;
    historyEmpty.textContent = "Session history cleared. New inspection records will appear here.";
  });

  window.addEventListener("beforeunload", stopCamera);
  updateSessionMetrics();
  setCameraState(false, "Camera offline");
  setModelState("OFFLINE", "Connect local inference API", false);
  clearDetections();
  checkService();
}
