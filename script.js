document.addEventListener('DOMContentLoaded', () => {
    // Theme Toggle
    const themeToggle = document.getElementById('theme-toggle');
    const html = document.documentElement;
    const icon = themeToggle.querySelector('i');

    // Check for saved theme
    const savedTheme = localStorage.getItem('theme');
    if (savedTheme) {
        html.setAttribute('data-theme', savedTheme);
        updateThemeIcon(savedTheme);
    }

    themeToggle.addEventListener('click', () => {
        const currentTheme = html.getAttribute('data-theme');
        const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
        
        html.setAttribute('data-theme', newTheme);
        localStorage.setItem('theme', newTheme);
        updateThemeIcon(newTheme);
    });

    function updateThemeIcon(theme) {
        if (theme === 'dark') {
            icon.classList.remove('fa-moon');
            icon.classList.add('fa-sun');
        } else {
            icon.classList.remove('fa-sun');
            icon.classList.add('fa-moon');
        }
    }

    // Navbar Active State
    const sections = document.querySelectorAll('section');
    const navLinks = document.querySelectorAll('.nav-links a');

    window.addEventListener('scroll', () => {
        let current = '';
        sections.forEach(section => {
            const sectionTop = section.offsetTop;
            const sectionHeight = section.clientHeight;
            if (pageYOffset >= (sectionTop - 200)) {
                current = section.getAttribute('id');
            }
        });

        navLinks.forEach(link => {
            link.classList.remove('active');
            if (link.getAttribute('href') === `#${current}`) {
                link.classList.add('active');
            }
        });
    });

    // File Upload Handling
    const dropZone = document.getElementById('drop-zone');
    const fileUpload = document.getElementById('file-upload');
    const fileNameDisplay = document.getElementById('file-name');

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        
        if (e.dataTransfer.files.length) {
            fileUpload.files = e.dataTransfer.files;
            updateFileName();
        }
    });

    fileUpload.addEventListener('change', updateFileName);

    function updateFileName() {
        if (fileUpload.files.length > 0) {
            fileNameDisplay.innerHTML = `<i class="fas fa-file-alt"></i> ${fileUpload.files[0].name}`;
            fileNameDisplay.style.color = 'var(--success)';
        }
    }

    // Analyze Button Logic
    const analyzeBtn = document.getElementById('analyze-btn');
    const loadingState = document.getElementById('loading-state');
    const resultsPanel = document.getElementById('results-panel');
    const mainScore = document.querySelector('.main-score');
    
    analyzeBtn.addEventListener('click', async () => {
        if (fileUpload.files.length === 0) {
            alert('Please upload a resume first.');
            return;
        }

        const jobDescription = document.getElementById('job-description').value;

        // Show loading state
        loadingState.style.display = 'flex';
        resultsPanel.style.display = 'none';

        const formData = new FormData();
        formData.append('file', fileUpload.files[0]);
        formData.append('job_description', jobDescription);

        try {
            const response = await fetch('http://127.0.0.1:8000/analyze', {
                method: 'POST',
                body: formData
            });
            
            const data = await response.json();
            
            loadingState.style.display = 'none';
            
            if (data.error) {
                alert('Error analyzing resume: ' + data.error);
                return;
            }

            resultsPanel.style.display = 'block';
            resultsPanel.scrollIntoView({ behavior: 'smooth', block: 'start' });

            // Update DOM elements with real data
            const score = data.score;
            document.querySelector('.classification').innerHTML = `Classification: <strong>${data.classification}</strong>`;
            
            // Metrics
            const metrics = document.querySelectorAll('.metric-value');
            if (metrics.length >= 4) {
                metrics[0].innerText = `${data.verbs.length} / 15`;
                metrics[1].innerText = data.features.readability_score.toFixed(1);
                metrics[2].innerText = data.features.resume_length;
                let sections = 0;
                if(data.features.has_education) sections++;
                if(data.features.has_experience) sections++;
                if(data.features.has_skills) sections++;
                metrics[3].innerText = `${sections} / 3`;
            }

            // Keyword updates
            const keywordContainer = document.querySelector('.keyword-feedback');
            if (keywordContainer) {
                const missingContainer = keywordContainer.querySelector('.keyword-group:nth-child(1) .tags');
                if (missingContainer) {
                    if (data.missing_kw && data.missing_kw.length > 0) {
                        missingContainer.innerHTML = data.missing_kw.slice(0, 15).map(k => `<span class="tag tag-missing">${k}</span>`).join('');
                    } else {
                        missingContainer.innerHTML = '<span style="color:var(--success);font-size:0.9rem;">Excellent! No critical keywords missing.</span>';
                    }
                }

                const matchedContainer = keywordContainer.querySelector('.keyword-group:nth-child(2) .tags');
                if (matchedContainer) {
                    if (data.matched_kw && data.matched_kw.length > 0) {
                        matchedContainer.innerHTML = data.matched_kw.slice(0, 15).map(k => `<span class="tag tag-matched">${k}</span>`).join('');
                    } else {
                        matchedContainer.innerHTML = '<span style="color:var(--danger);font-size:0.9rem;">No matches found.</span>';
                    }
                }
            }

            // Structural insights update
            const structContainer = document.querySelector('.structural-feedback .feedback-list');
            if(structContainer) {
                let html = '';
                if(!data.features.has_experience) {
                    html += '<li class="warning"><i class="fas fa-exclamation-triangle"></i> Add a clear Experience section.</li>';
                }
                if(!data.features.has_skills) {
                    html += '<li class="warning"><i class="fas fa-exclamation-triangle"></i> Include a Skills section.</li>';
                }
                if(!data.features.has_education) {
                    html += '<li class="warning"><i class="fas fa-exclamation-triangle"></i> Ensure Education is explicitly labeled.</li>';
                }
                if(data.verbs.length < 15) {
                    html += '<li class="warning"><i class="fas fa-exclamation-triangle"></i> Increase action verb usage to sound more dynamic.</li>';
                }
                
                if(data.features.resume_length < 300) {
                    html += '<li class="info"><i class="fas fa-info-circle"></i> Word count is low. Expand on your responsibilities.</li>';
                } else if(data.features.resume_length > 1000) {
                    html += '<li class="info"><i class="fas fa-info-circle"></i> Word count is high. Try condensing your information.</li>';
                } else {
                    html += '<li class="success"><i class="fas fa-check"></i> Word count is optimal.</li>';
                }

                if(html === '') {
                    html = '<li class="success"><i class="fas fa-check"></i> Structure looks great!</li>';
                }
                structContainer.innerHTML = html;
            }

            // Animate score
            animateScore(mainScore, Math.round(score));
            
        } catch (error) {
            loadingState.style.display = 'none';
            alert('Failed to connect to the backend server. Make sure the FastAPI backend is running on port 8000.');
            console.error(error);
        }
    });

    function animateScore(element, targetScore) {
        let currentScore = 0;
        const speed = 20; // ms per step
        
        // Reset element before animating
        element.style.background = `conic-gradient(var(--bg-secondary) 100%, var(--bg-secondary) 0)`;
        
        const interval = setInterval(() => {
            if (currentScore >= targetScore) {
                clearInterval(interval);
            } else {
                currentScore++;
                element.style.background = `conic-gradient(var(--primary) ${currentScore}%, var(--bg-secondary) 0)`;
                element.querySelector('.progress-value').innerText = `${currentScore}%`;
            }
        }, speed);
    }
});
