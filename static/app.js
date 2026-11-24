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

    // 3. Background Job Status Polling
    const jobPoller = document.querySelector("[data-job-id]");
    if (jobPoller) {
        const jobId = jobPoller.dataset.jobId;
        const progressBar = jobPoller.querySelector(".job-progress-bar");
        const statusText = jobPoller.querySelector(".job-status-text");

        const interval = setInterval(function () {
            fetch("/api/v1/jobs/" + jobId)
                .then(function (res) { return res.json(); })
                .then(function (data) {
                    if (data.status === "completed") {
                        clearInterval(interval);
                        if (progressBar) progressBar.style.width = "100%";
                        if (statusText) statusText.textContent = "Analysis complete! Redirecting to results...";
                        setTimeout(function () {
                            window.location.href = data.redirect_url || "/results";
                        }, 500);
                    } else if (data.status === "failed") {
                        clearInterval(interval);
                        if (statusText) {
                            statusText.textContent = "Analysis failed: " + (data.error || "Unknown error");
                            statusText.classList.add("error");
                        }
                    } else if (data.status === "running") {
                        if (progressBar) progressBar.style.width = "65%";
                        if (statusText) statusText.textContent = "Evaluating quality rules and semantic embeddings...";
                    }
                })
                .catch(function (err) {
                    console.error("Job poll error:", err);
                });
        }, 1200);
    }
});
