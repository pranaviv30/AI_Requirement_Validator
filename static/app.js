// ReqVerify Interactive Client Logic

document.addEventListener("DOMContentLoaded", function () {
    // 1. Theme Management (Light / Dark mode)
    const themeToggleBtn = document.getElementById("theme-toggle");
    const storedTheme = localStorage.getItem("reqverify-theme");
    const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
    const currentTheme = storedTheme || (prefersDark ? "dark" : "light");

    function applyTheme(theme) {
        document.documentElement.setAttribute("data-theme", theme);
        localStorage.setItem("reqverify-theme", theme);
        if (themeToggleBtn) {
            const icon = themeToggleBtn.querySelector(".theme-icon");
            const label = themeToggleBtn.querySelector(".theme-label");
            if (theme === "dark") {
                if (icon) icon.textContent = "☀️";
                if (label) label.textContent = "Light Mode";
            } else {
                if (icon) icon.textContent = "🌙";
                if (label) label.textContent = "Dark Mode";
            }
        }
    }

    applyTheme(currentTheme);

    if (themeToggleBtn) {
        themeToggleBtn.addEventListener("click", function () {
            const active = document.documentElement.getAttribute("data-theme") || "light";
            applyTheme(active === "dark" ? "light" : "dark");
        });
    }

    // 2. Clipboard Copy Button Feedback
    document.querySelectorAll(".copy-button").forEach(function (button) {
        button.addEventListener("click", function () {
            const textToCopy = button.dataset.copy || "";
            navigator.clipboard.writeText(textToCopy).then(function () {
                const prev = button.textContent;
                button.textContent = "✓ Copied";
                button.classList.add("copied");
                setTimeout(function () {
                    button.textContent = prev;
                    button.classList.remove("copied");
                }, 1600);
            });
        });
    });

    // 3. Startup Models Loading & Topbar Status Poller (500ms)
    const modelsBanner = document.getElementById("models-loading-banner");
    const modelsStage = document.getElementById("models-loading-stage");
    const modelsElapsed = document.getElementById("models-elapsed-sec");
    const modelsEst = document.getElementById("models-wait-est");
    const topbarStatus = document.getElementById("topbar-model-status");

    function updateModelStatusUI(st) {
        if (modelsStage && st.stage) {
            modelsStage.textContent = st.stage;
        }
        if (modelsElapsed && typeof st.elapsed_seconds === "number") {
            modelsElapsed.textContent = String(st.elapsed_seconds);
        }
        if (modelsEst && typeof st.elapsed_seconds === "number") {
            modelsEst.textContent = String(Math.max(1, 15 - st.elapsed_seconds));
        }
        if (topbarStatus) {
            if (st.core_ready) {
                topbarStatus.textContent = "Ready";
                topbarStatus.classList.remove("draft");
                topbarStatus.classList.add("active");
            } else {
                const sec = typeof st.elapsed_seconds === "number" ? st.elapsed_seconds : 0;
                topbarStatus.textContent = "Loading models (" + sec + " s)";
                topbarStatus.classList.remove("active");
                topbarStatus.classList.add("draft");
            }
        }
        if (st.core_ready && modelsBanner) {
            modelsBanner.classList.add("hidden");
        }
    }

    if ((modelsBanner && modelsBanner.dataset.modelsLoading === "1") || (topbarStatus && topbarStatus.classList.contains("draft"))) {
        const modelTimer = setInterval(function () {
            fetch("/api/v1/models-status")
                .then(function (r) { return r.json(); })
                .then(function (st) {
                    updateModelStatusUI(st);
                    if (st.core_ready) {
                        clearInterval(modelTimer);
                    }
                })
                .catch(function () {});
        }, 500);
    }

    // 4. Async Analysis Submission & Real-Stage Polling (500ms)
    const analyzeForm = document.getElementById("analyze-form");
    const progressPanel = document.getElementById("analysis-progress-panel");
    const submitBtn = document.getElementById("analyze-submit-btn");
    const errorBox = document.getElementById("analysis-error-box");
    const errorText = document.getElementById("analysis-error-text");
    const retryBtn = document.getElementById("analysis-retry-btn");
    let activeInterval = null;

    function startPolling(jobId) {
        if (!progressPanel) return;
        const progressBar = progressPanel.querySelector(".job-progress-bar");
        const statusText = progressPanel.querySelector(".job-status-text");
        progressPanel.classList.remove("hidden");
        if (errorBox) errorBox.classList.add("hidden");
        if (submitBtn) {
            submitBtn.disabled = true;
            submitBtn.textContent = "Analysis running...";
        }
        if (activeInterval) clearInterval(activeInterval);

        const pollOnce = function () {
            fetch("/api/v1/jobs/" + encodeURIComponent(jobId))
                .then(function (res) {
                    if (!res.ok) throw new Error("Unable to check job status (" + res.status + ")");
                    return res.json();
                })
                .then(function (data) {
                    if (progressBar && typeof data.progress === "number") {
                        progressBar.style.width = Math.max(8, data.progress) + "%";
                    }
                    if (statusText && data.stage) {
                        statusText.textContent = data.stage;
                    }
                    if (data.status === "completed") {
                        clearInterval(activeInterval);
                        activeInterval = null;
                        if (progressBar) progressBar.style.width = "100%";
                        if (statusText) statusText.textContent = "Analysis complete! Redirecting to results...";
                        window.location.href = data.redirect_url || "/results";
                    } else if (data.status === "failed") {
                        clearInterval(activeInterval);
                        activeInterval = null;
                        if (statusText) statusText.textContent = "Analysis failed.";
                        if (errorText) errorText.textContent = data.error || "Unknown analysis error.";
                        if (errorBox) errorBox.classList.remove("hidden");
                        if (submitBtn) {
                            submitBtn.disabled = false;
                            submitBtn.textContent = "Analyze requirements";
                        }
                    }
                })
                .catch(function (err) {
                    console.error("Job poll error:", err);
                });
        };

        pollOnce();
        activeInterval = setInterval(pollOnce, 500);
    }

    if (progressPanel && progressPanel.dataset.jobId) {
        startPolling(progressPanel.dataset.jobId);
    }

    if (analyzeForm && progressPanel) {
        analyzeForm.addEventListener("submit", function (event) {
            event.preventDefault();
            const statusText = progressPanel.querySelector(".job-status-text");
            const progressBar = progressPanel.querySelector(".job-progress-bar");
            progressPanel.classList.remove("hidden");
            if (errorBox) errorBox.classList.add("hidden");
            if (progressBar) progressBar.style.width = "8%";
            if (statusText) statusText.textContent = "Analysis in progress...";
            if (submitBtn) {
                submitBtn.disabled = true;
                submitBtn.textContent = "Analyzing...";
            }

            const formData = new FormData(analyzeForm);
            formData.append("async", "1");

            fetch(analyzeForm.getAttribute("action") || "/analyze", {
                method: "POST",
                headers: { "X-Requested-With": "XMLHttpRequest" },
                body: formData
            })
                .then(function (res) {
                    return res.json().then(function (payload) {
                        return { ok: res.ok, payload: payload };
                    });
                })
                .then(function (result) {
                    if (result.ok && result.payload.job_id) {
                        startPolling(result.payload.job_id);
                    } else {
                        if (statusText) statusText.textContent = "Could not start analysis.";
                        if (errorText) errorText.textContent = result.payload.error || "Submission rejected.";
                        if (errorBox) errorBox.classList.remove("hidden");
                        if (submitBtn) {
                            submitBtn.disabled = false;
                            submitBtn.textContent = "Analyze requirements";
                        }
                    }
                })
                .catch(function (err) {
                    if (statusText) statusText.textContent = "Network error while submitting.";
                    if (errorText) errorText.textContent = err.message || "Please try again.";
                    if (errorBox) errorBox.classList.remove("hidden");
                    if (submitBtn) {
                        submitBtn.disabled = false;
                        submitBtn.textContent = "Analyze requirements";
                    }
                });
        });
    }

    if (retryBtn && analyzeForm) {
        retryBtn.addEventListener("click", function () {
            if (errorBox) errorBox.classList.add("hidden");
            analyzeForm.dispatchEvent(new Event("submit", { cancelable: true }));
        });
    }
});
