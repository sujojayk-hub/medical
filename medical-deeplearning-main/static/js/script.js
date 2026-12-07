// Client-side script for HealthCare AI Assistant

document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initPredictionDashboard();
    initTrainingControllers();
    initDatasetUploaders();
    initContactForm();
});

// --- Theme Management (Light/Dark Mode) ---
function initTheme() {
    const themeToggleBtn = document.getElementById("themeToggleBtn");
    if (!themeToggleBtn) return;

    // Load saved theme or default to light
    const currentTheme = localStorage.getItem("theme") || "light";
    document.documentElement.setAttribute("data-theme", currentTheme);
    updateThemeIcon(currentTheme);

    themeToggleBtn.addEventListener("click", () => {
        const activeTheme = document.documentElement.getAttribute("data-theme");
        const newTheme = activeTheme === "light" ? "dark" : "light";
        
        document.documentElement.setAttribute("data-theme", newTheme);
        localStorage.setItem("theme", newTheme);
        updateThemeIcon(newTheme);
    });
}

function updateThemeIcon(theme) {
    const themeToggleBtn = document.getElementById("themeToggleBtn");
    if (!themeToggleBtn) return;
    
    const icon = themeToggleBtn.querySelector("i");
    if (theme === "dark") {
        icon.className = "fa-solid fa-sun";
        themeToggleBtn.title = "Toggle Light Mode";
    } else {
        icon.className = "fa-solid fa-moon";
        themeToggleBtn.title = "Toggle Dark Mode";
    }
}


// --- Prediction System (Dynamic Form & API Integration) ---
function initPredictionDashboard() {
    const form = document.getElementById("predictionForm");
    if (!form) return;

    const systemName = form.dataset.system;
    const fieldsContainer = document.getElementById("dynamicFormFields");

    // 1. Fetch feature metadata and render form dynamically
    fetch(`/api/features/${systemName}`)
        .then(response => {
            if (!response.ok) throw new Error("Failed to load feature metadata");
            return response.json();
        })
        .then(data => {
            renderFormFields(data.features, fieldsContainer);
        })
        .catch(err => {
            console.error(err);
            fieldsContainer.innerHTML = `
                <div class="col-12 alert alert-danger">
                    <i class="fa-solid fa-circle-exclamation me-2"></i>
                    Failed to render patient form: ${err.message}
                </div>
            `;
        });

    // 2. Intercept prediction form submission
    form.addEventListener("submit", (e) => {
        e.preventDefault();
        
        // HTML5 Validation
        if (!form.checkValidity()) {
            e.stopPropagation();
            form.classList.add("was-validated");
            return;
        }

        // Toggle UI dashboard state
        toggleResultState("loading");

        // Collect form data
        const formData = {};
        const inputs = form.querySelectorAll("input, select");
        inputs.forEach(input => {
            if (input.name) {
                formData[input.name] = input.value;
            }
        });

        // Send API request
        fetch(`/api/predict/${systemName}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(formData)
        })
        .then(response => {
            if (!response.ok) return response.json().then(err => { throw new Error(err.error || "Prediction failed") });
            return response.json();
        })
        .then(result => {
            renderPredictionResult(result);
        })
        .catch(err => {
            console.error(err);
            alert(`Diagnostic Prediction Failed: ${err.message}`);
            toggleResultState("idle");
        });
    });
}

function renderFormFields(features, container) {
    container.innerHTML = ""; // Clear loader skeleton
    
    features.forEach(feat => {
        const colDiv = document.createElement("div");
        // Categorical fields or inputs with long labels get full width (col-12), numeric inputs get half width (col-md-6)
        colDiv.className = feat.type === "select" || feat.name === "GeneticRisk" ? "col-12" : "col-md-6";

        const label = document.createElement("label");
        label.className = "form-label small fw-bold mb-1";
        label.setAttribute("for", `input_${feat.name}`);
        label.textContent = feat.label;

        let inputElement;
        if (feat.type === "select") {
            inputElement = document.createElement("select");
            inputElement.className = "form-select";
            inputElement.required = true;
            
            feat.options.forEach(opt => {
                const optElem = document.createElement("option");
                optElem.value = opt;
                optElem.textContent = opt;
                if (opt === feat.default) optElem.selected = true;
                inputElement.appendChild(optElem);
            });
        } else {
            inputElement = document.createElement("input");
            inputElement.type = "number";
            inputElement.className = "form-control";
            inputElement.required = true;
            
            if (feat.min !== undefined) inputElement.min = feat.min;
            if (feat.max !== undefined) inputElement.max = feat.max;
            if (feat.step !== undefined) inputElement.step = feat.step;
            if (feat.placeholder) inputElement.placeholder = feat.placeholder;
            if (feat.default !== undefined) inputElement.value = feat.default;
        }

        inputElement.id = `input_${feat.name}`;
        inputElement.name = feat.name;

        colDiv.appendChild(label);
        colDiv.appendChild(inputElement);
        
        // Add individual input validation feedback helper
        const feedback = document.createElement("div");
        feedback.className = "invalid-feedback";
        feedback.textContent = `Please enter a valid value (${feat.min || 0} - ${feat.max || ''}).`;
        colDiv.appendChild(feedback);

        container.appendChild(colDiv);
    });
}

function toggleResultState(state) {
    const idleCard = document.getElementById("resultIdleState");
    const loadingCard = document.getElementById("resultLoadingState");
    const activeCard = document.getElementById("resultActiveState");

    if (state === "idle") {
        idleCard.classList.remove("d-none");
        loadingCard.classList.add("d-none");
        activeCard.classList.add("d-none");
    } else if (state === "loading") {
        idleCard.classList.add("d-none");
        loadingCard.classList.remove("d-none");
        activeCard.classList.add("d-none");
    } else if (state === "active") {
        idleCard.classList.add("d-none");
        loadingCard.classList.add("d-none");
        activeCard.classList.remove("d-none");
    }
}

function renderPredictionResult(res) {
    // UI elements mapping
    const header = document.getElementById("resultHeader");
    const title = document.getElementById("resultTitle");
    const timestamp = document.getElementById("resultTimestamp");
    const icon = document.getElementById("resultIcon");
    const bar = document.getElementById("resultProgressBar");
    const percent = document.getElementById("resultPercentage");
    const confidence = document.getElementById("resultConfidence");
    const riskLevel = document.getElementById("resultRiskLevel");
    const recText = document.getElementById("resultRecommendationText");
    const recBox = document.getElementById("resultRecommendationBox");
    const table = document.getElementById("resultInputsTable");

    // 1. Theme formatting based on risk score
    // Remove custom header classes
    header.classList.remove("bg-success-custom", "bg-warning-custom", "bg-danger-custom");
    recBox.className = "p-3 rounded-3 mb-4 ";

    if (res.risk_level === "low") {
        header.classList.add("bg-success-custom");
        recBox.classList.add("bg-success-light");
        icon.className = "fa-solid fa-circle-check fs-2 mb-2";
    } else if (res.risk_level === "medium") {
        header.classList.add("bg-warning-custom");
        recBox.classList.add("bg-warning-light");
        icon.className = "fa-solid fa-triangle-exclamation fs-2 mb-2";
    } else {
        header.classList.add("bg-danger-custom");
        recBox.classList.add("bg-danger-light");
        icon.className = "fa-solid fa-circle-radiation fs-2 mb-2";
    }

    // 2. Set text variables
    title.textContent = res.prediction;
    timestamp.textContent = `Diagnostic Computed at: ${res.timestamp}`;
    
    // Probability Bar
    const probPercentage = Math.round(res.probability * 100);
    bar.style.width = `${probPercentage}%`;
    percent.textContent = `${probPercentage}%`;
    
    // Confidence & Risk tags
    confidence.textContent = `${Math.round(res.confidence)}%`;
    riskLevel.textContent = res.risk_level.toUpperCase();
    recText.textContent = res.recommendation;

    // 3. Render submitted parameters table
    table.innerHTML = "";
    Object.entries(res.inputs_analyzed).forEach(([key, val]) => {
        const row = document.createElement("tr");
        row.innerHTML = `
            <td class="fw-bold text-dark py-1.5 px-3">${key}</td>
            <td class="text-end py-1.5 px-3">${val}</td>
        `;
        table.appendChild(row);
    });

    // Toggle container visible
    toggleResultState("active");
}


// --- Model Retraining System (Asynchronous polling) ---
function initTrainingControllers() {
    const retrainButtons = document.querySelectorAll(".retrain-trigger, .train-model-btn");
    retrainButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            const systemName = btn.dataset.system;
            
            // Set visual loading state
            btn.disabled = true;
            btn.innerHTML = `<i class="fa-solid fa-arrows-rotate fa-spin me-2"></i>Training Neural Network...`;

            fetch(`/api/train/${systemName}`, { method: "POST" })
                .then(response => {
                    if (!response.ok) return response.json().then(err => { throw new Error(err.error) });
                    return response.json();
                })
                .then(data => {
                    if (data.status === "training_started" || data.status === "already training") {
                        // Start polling training state
                        pollTrainingStatus(systemName, btn);
                    }
                })
                .catch(err => {
                    alert(`Training initiation failed: ${err.message}`);
                    btn.disabled = false;
                    btn.innerHTML = `<i class="fa-solid fa-arrows-rotate me-2"></i>Retrain Model`;
                });
        });
    });
}

function pollTrainingStatus(systemName, btn) {
    const pollInterval = setInterval(() => {
        fetch("/api/status")
            .then(res => res.json())
            .then(status => {
                const sysStatus = status[systemName];
                if (!sysStatus.training_active) {
                    clearInterval(pollInterval);
                    if (sysStatus.model_trained) {
                        btn.innerHTML = `<i class="fa-solid fa-check me-2"></i>Model Trained Successfully!`;
                        btn.className = btn.className.replace("btn-outline-primary", "btn-success").replace("btn-warning", "btn-success");
                        setTimeout(() => {
                            window.location.reload();
                        }, 1200);
                    } else {
                        btn.disabled = false;
                        btn.innerHTML = `<i class="fa-solid fa-triangle-exclamation me-2"></i>Training Failed`;
                        alert(`Training failed: ${sysStatus.error_message}`);
                    }
                }
            })
            .catch(err => {
                console.error("Error checking training status:", err);
            });
    }, 2500);
}


// --- Dataset Uploaders ---
function initDatasetUploaders() {
    const uploadForms = document.querySelectorAll(".upload-form");
    uploadForms.forEach(form => {
        form.addEventListener("submit", (e) => {
            e.preventDefault();
            const systemName = form.dataset.system;
            const fileInput = form.querySelector('input[type="file"]');
            const progress = form.querySelector('.upload-progress');
            const submitBtn = form.querySelector('button[type="submit"]');

            if (!fileInput.files || fileInput.files.length === 0) return;

            const file = fileInput.files[0];
            const formData = new FormData();
            formData.append("file", file);

            // UI adjustments
            submitBtn.disabled = true;
            progress.classList.remove("d-none");

            fetch(`/api/upload/${systemName}`, {
                method: "POST",
                body: formData
            })
            .then(response => {
                if (!response.ok) return response.json().then(err => { throw new Error(err.error) });
                return response.json();
            })
            .then(data => {
                submitBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin me-2"></i>Training Model...`;
                // Poll progress of training since upload triggers training immediately
                pollTrainingStatusAfterUpload(systemName, submitBtn);
            })
            .catch(err => {
                alert(`Upload failed: ${err.message}`);
                submitBtn.disabled = false;
                progress.classList.add("d-none");
            });
        });
    });
}

function pollTrainingStatusAfterUpload(systemName, btn) {
    const pollInterval = setInterval(() => {
        fetch("/api/status")
            .then(res => res.json())
            .then(status => {
                const sysStatus = status[systemName];
                if (!sysStatus.training_active) {
                    clearInterval(pollInterval);
                    if (sysStatus.model_trained) {
                        btn.innerHTML = `<i class="fa-solid fa-circle-check me-2"></i>Ready!`;
                        btn.className = "btn btn-success btn-sm";
                        setTimeout(() => {
                            window.location.reload();
                        }, 1200);
                    } else {
                        btn.disabled = false;
                        btn.innerHTML = `Failed`;
                        alert(`Preprocessing/Training failed: ${sysStatus.error_message}`);
                    }
                }
            })
            .catch(err => {
                console.error(err);
            });
    }, 2500);
}


// --- Contact Form Handling ---
function initContactForm() {
    const contactForm = document.getElementById("contactForm");
    if (!contactForm) return;

    contactForm.addEventListener("submit", (e) => {
        e.preventDefault();
        
        if (!contactForm.checkValidity()) {
            e.stopPropagation();
            contactForm.classList.add("was-validated");
            return;
        }

        const submitBtn = document.getElementById("contactSubmitBtn");
        const alertBox = document.getElementById("contactSuccessAlert");
        const nameInput = document.getElementById("contactName");
        const emailInput = document.getElementById("contactEmail");
        const messageInput = document.getElementById("contactMessage");

        // UI Feedback
        submitBtn.disabled = true;
        submitBtn.innerHTML = `<i class="fa-solid fa-spinner fa-spin me-2"></i>Sending Inquiry...`;

        const payload = {
            name: nameInput ? nameInput.value : '',
            email: emailInput ? emailInput.value : '',
            message: messageInput ? messageInput.value : ''
        };

        fetch('/api/contact', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(err => { throw new Error(err.error || "Failed to submit contact form") });
            }
            return response.json();
        })
        .then(data => {
            submitBtn.classList.add("d-none");
            contactForm.classList.add("d-none");
            alertBox.classList.remove("d-none");
            alertBox.classList.add("d-flex");
        })
        .catch(err => {
            console.error("Contact Form Error:", err);
            alert("Failed to send message: " + err.message);
            submitBtn.disabled = false;
            submitBtn.innerHTML = `<i class="fa-solid fa-paper-plane me-2"></i>Send Message`;
        });
    });
}
