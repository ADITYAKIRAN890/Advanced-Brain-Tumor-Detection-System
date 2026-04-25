document.addEventListener('DOMContentLoaded', () => {
    const fileInput = document.getElementById('mri_image');
    const fileNameDisplay = document.getElementById('file-name-display');
    const form = document.getElementById('prediction-form');
    const analyzeBtn = document.getElementById('analyze-btn');
    const imagePreview = document.getElementById('image-preview');
    const fileUploadBox = document.getElementById('file-upload-box');
    const uploadContent = fileUploadBox.querySelector('.upload-content');
    
    // Prevent Defaults
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        fileUploadBox.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    // Highlighting
    ['dragenter', 'dragover'].forEach(eventName => {
        fileUploadBox.addEventListener(eventName, () => {
            fileUploadBox.style.borderColor = 'var(--primary-blue)';
            fileUploadBox.style.background = '#e0e7ff';
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        fileUploadBox.addEventListener(eventName, () => {
            fileUploadBox.style.borderColor = '';
            fileUploadBox.style.background = '';
        }, false);
    });

    // Drop Execution
    fileUploadBox.addEventListener('drop', handleDrop, false);

    function handleDrop(e) {
        let dt = e.dataTransfer;
        let files = dt.files;
        if (files.length > 0) {
            fileInput.files = files;
            updateFileName();
        }
    }

    fileInput.addEventListener('change', updateFileName);

    function updateFileName() {
        if (fileInput.files.length > 0) {
            const file = fileInput.files[0];
            uploadContent.classList.add('hidden');

            const reader = new FileReader();
            reader.onload = function(e) {
                imagePreview.src = e.target.result;
                imagePreview.classList.remove('hidden');
            }
            reader.readAsDataURL(file);
        } else {
            uploadContent.classList.remove('hidden');
            imagePreview.classList.add('hidden');
            imagePreview.src = '';
        }
    }

    // Pipeline Submittal
    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        if (fileInput.files.length === 0) {
            alert('Please select an MRI image to automatically analyze.');
            return;
        }

        analyzeBtn.innerHTML = '<span class="spinner"></span> Executing Clinical Read...';
        analyzeBtn.disabled = true;

        const formData = new FormData(form);
        const presetLang = document.getElementById('preset-language').value;
        formData.append('preset_language', presetLang);

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || 'Server responded with an unknown error.');
            }

            displayResults(data);

        } catch (error) {
            console.error('Error:', error);
            alert(`Analysis Pipeline Interrupted: ${error.message}`);
        } finally {
            analyzeBtn.textContent = 'Initiate Automated Diagnostic';
            analyzeBtn.disabled = false;
        }
    });
});

function displayResults(data) {
    // Wizard Form Transition
    document.getElementById('wizard-step-1').classList.add('hidden');
    document.getElementById('wizard-step-2').classList.remove('hidden');

    // Mount Patient Info
    if (data.patientDetails) {
        document.getElementById('res-patient-name').textContent = data.patientDetails.name || 'Patient Name';
        const initials = data.patientDetails.name ? data.patientDetails.name.substring(0, 2).toUpperCase() : '?';
        document.getElementById('res-patient-initials').textContent = initials;
        document.getElementById('res-patient-meta').textContent = `${data.patientDetails.age} yrs • ${data.patientDetails.gender} • ${data.patientDetails.symptoms}`;
    }

    // Mount Configuration
    const modelLabel = data.model_used || 'SVM Pipeline';
    document.getElementById('res-classification-text').innerHTML = `Classification: <strong>${data.prediction}</strong> • ${modelLabel}`;
    
    if(data.image_url) {
        document.getElementById('res-image-original').src = data.image_url + "?t=" + new Date().getTime();
    }

    // Probability Matrices Mount
    const probTbody = document.getElementById('prob-tbody');
    probTbody.innerHTML = '';

    if (data.probabilities && Object.keys(data.probabilities).length > 0) {
        let sortable = [];
        for (var c in data.probabilities) {
            sortable.push([c, data.probabilities[c]]);
        }
        sortable.sort(function(a, b) {
            return b[1] - a[1];
        });

        sortable.forEach(item => {
            const tr = document.createElement('tr');
            
            const tdName = document.createElement('td');
            tdName.textContent = item[0];
            if (item[0] === data.prediction) {
                tdName.style.color = 'var(--primary-blue)';
                tdName.style.fontWeight = '600';
            }
            
            const tdVal = document.createElement('td');
            tdVal.textContent = `${item[1]}%`;
            
            tr.appendChild(tdName);
            tr.appendChild(tdVal);
            probTbody.appendChild(tr);
        });
    }

    // NLP NLP Narrative Injection 
    const reportBox = document.getElementById('nlp-report-box');
    if (data.narrative_html) {
        reportBox.innerHTML = data.narrative_html;
        reportBox.classList.remove('hidden');
    } else {
        reportBox.innerHTML = '';
        reportBox.classList.add('hidden');
    }
}

function resetForm() {
    // Reverse Wizard Phase
    document.getElementById('wizard-step-2').classList.add('hidden');
    document.getElementById('wizard-step-1').classList.remove('hidden');
    
    // Core Reset
    const form = document.getElementById('prediction-form');
    form.reset();
    
    // UI Reset
    document.querySelector('.upload-content').classList.remove('hidden');
    const imgPreview = document.getElementById('image-preview');
    imgPreview.classList.add('hidden');
    imgPreview.src = '';
    
    document.getElementById('nlp-report-box').classList.add('hidden');
    document.getElementById('nlp-report-box').innerHTML = '';
}

// ========== STEP NAVIGATION ==========
function showStep(stepId) {
    document.querySelectorAll('.wizard-card').forEach(card => card.classList.add('hidden'));
    document.getElementById(stepId).classList.remove('hidden');
    
    // Update nav active state
    const navSpans = document.querySelectorAll('.nav-links > span');
    navSpans.forEach(s => s.classList.remove('active'));
    if (stepId === 'wizard-step-3') {
        navSpans[1].classList.add('active');
    } else {
        navSpans[0].classList.add('active');
    }
}

// Wire up navbar History link
document.querySelectorAll('.nav-links > span')[1].addEventListener('click', () => loadHistory());
document.querySelectorAll('.nav-links > span')[0].addEventListener('click', () => showStep('wizard-step-1'));

// ========== HISTORY ==========
async function loadHistory() {
    showStep('wizard-step-3');
    
    try {
        const response = await fetch('/api/history');
        const reports = await response.json();
        
        const container = document.getElementById('history-list');
        const emptyState = document.getElementById('history-empty');
        
        // Clear old dynamic cards
        container.querySelectorAll('.history-card').forEach(c => c.remove());
        
        if (reports.length === 0) {
            emptyState.classList.remove('hidden');
            return;
        }
        
        emptyState.classList.add('hidden');
        
        reports.forEach(report => {
            const date = new Date(report.timestamp);
            const formatted = date.toLocaleDateString('en-IN', {
                day: 'numeric', month: 'short', year: 'numeric',
                hour: '2-digit', minute: '2-digit'
            });
            
            const card = document.createElement('div');
            card.className = 'history-card';
            card.innerHTML = `
                <div class="history-card-info">
                    <span class="name">${report.patient_name || 'Patient'}</span>
                    <span class="meta">${formatted} • ${report.confidence}</span>
                </div>
                <div class="history-card-actions">
                    <span class="history-badge">${report.prediction}</span>
                    <button class="btn-icon" title="Delete" onclick="event.stopPropagation(); deleteReport('${report.id}')">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"></polyline><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path></svg>
                    </button>
                </div>
            `;
            card.addEventListener('click', () => viewReport(report.id));
            container.appendChild(card);
        });
        
    } catch (err) {
        console.error('Failed to load history:', err);
    }
}

async function viewReport(reportId) {
    try {
        const response = await fetch(`/api/history/${reportId}`);
        const data = await response.json();
        
        showStep('wizard-step-4');
        
        // Mount Patient Info
        document.getElementById('saved-patient-name').textContent = data.patient_name || 'Patient Name';
        const initials = data.patient_name ? data.patient_name.substring(0, 2).toUpperCase() : '?';
        document.getElementById('saved-patient-initials').textContent = initials;
        
        let ageStr = data.patient_age ? `${data.patient_age} yrs` : 'Unknown yrs';
        let genderStr = data.patient_gender || 'Unknown gender';
        let symStr = data.symptoms || 'Unknown symptoms';
        document.getElementById('saved-patient-meta').textContent = `${ageStr} • ${genderStr} • ${symStr}`;

        // Timestamp
        const date = new Date(data.timestamp);
        document.getElementById('saved-report-timestamp').textContent = 
            `Generated on ${date.toLocaleDateString('en-IN', { day: 'numeric', month: 'long', year: 'numeric', hour: '2-digit', minute: '2-digit' })}`;
        
        // Classification
        const modelLabel = data.model_used || 'SVM Pipeline';
        document.getElementById('saved-classification-text').innerHTML = 
            `Classification: <strong>${data.prediction}</strong> • ${modelLabel} • ${data.confidence}`;
        
        // Image
        document.getElementById('saved-image').src = data.image_url;
        
        // Probabilities
        const tbody = document.getElementById('saved-prob-tbody');
        tbody.innerHTML = '';
        if (data.probabilities) {
            let sorted = Object.entries(data.probabilities).sort((a, b) => b[1] - a[1]);
            sorted.forEach(([name, val]) => {
                const tr = document.createElement('tr');
                const tdN = document.createElement('td');
                tdN.textContent = name;
                if (name === data.prediction) {
                    tdN.style.color = 'var(--primary-blue)';
                    tdN.style.fontWeight = '600';
                }
                const tdV = document.createElement('td');
                tdV.textContent = `${val}%`;
                tr.appendChild(tdN);
                tr.appendChild(tdV);
                tbody.appendChild(tr);
            });
        }
        
        // Narrative
        const reportBox = document.getElementById('saved-nlp-report');
        reportBox.innerHTML = data.narrative_html || '<p style="color:var(--text-secondary)">No narrative was generated for this report.</p>';
        
    } catch (err) {
        console.error('Failed to load report:', err);
    }
}

async function deleteReport(reportId) {
    if (!confirm('Delete this report permanently?')) return;
    
    try {
        await fetch(`/api/history/${reportId}`, { method: 'DELETE' });
        loadHistory(); // Refresh list
    } catch (err) {
        console.error('Failed to delete:', err);
    }
}

// ========== SETTINGS MENU ==========


// Hamburger toggle
document.getElementById('hamburger-btn').addEventListener('click', (e) => {
    e.stopPropagation();
    document.getElementById('settings-dropdown').classList.toggle('hidden');
});

// Close dropdown when clicking outside
document.addEventListener('click', (e) => {
    const dropdown = document.getElementById('settings-dropdown');
    const btn = document.getElementById('hamburger-btn');
    if (!dropdown.contains(e.target) && !btn.contains(e.target)) {
        dropdown.classList.add('hidden');
    }
});

// Theme Switching
function setTheme(theme) {
    const html = document.documentElement;
    
    if (theme === 'system') {
        html.removeAttribute('data-theme');
        const prefersDark = window.matchMedia('(prefers-color-scheme: dark)').matches;
        if (prefersDark) html.setAttribute('data-theme', 'dark');
    } else {
        html.setAttribute('data-theme', theme);
    }
    
    localStorage.setItem('neurodiag-theme', theme);
    
    // Update active button
    document.querySelectorAll('.theme-btn').forEach(btn => {
        btn.classList.toggle('active', btn.dataset.theme === theme);
    });
}

document.querySelectorAll('.theme-btn').forEach(btn => {
    btn.addEventListener('click', () => setTheme(btn.dataset.theme));
});

// Apply saved theme on load
const savedTheme = localStorage.getItem('neurodiag-theme') || 'system';
setTheme(savedTheme);

// Listen for system theme changes
window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    if (localStorage.getItem('neurodiag-theme') === 'system') setTheme('system');
});

// Auto Rerun Toggle
document.getElementById('auto-rerun-btn').addEventListener('click', () => {
    const toggle = document.getElementById('auto-rerun-toggle');
    toggle.classList.toggle('on');
});

// Keyboard Shortcuts
document.addEventListener('keydown', (e) => {
    // Only trigger if not typing in an input field
    if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;
    
    if (e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        location.reload();
    }
    if (e.key === 'c' || e.key === 'C') {
        e.preventDefault();
        resetForm();
    }
});

// Screen Recording
let mediaRecorder = null;
let recordedChunks = [];

document.getElementById('record-screen-btn').addEventListener('click', async () => {
    const btn = document.getElementById('record-screen-btn');
    
    if (mediaRecorder && mediaRecorder.state === 'recording') {
        mediaRecorder.stop();
        btn.querySelector('span').textContent = 'Record screen';
        return;
    }
    
    try {
        const stream = await navigator.mediaDevices.getDisplayMedia({ 
            video: { mediaSource: 'screen' } 
        });
        recordedChunks = [];
        mediaRecorder = new MediaRecorder(stream, { mimeType: 'video/webm' });
        
        mediaRecorder.ondataavailable = (e) => {
            if (e.data.size > 0) recordedChunks.push(e.data);
        };
        
        mediaRecorder.onstop = () => {
            const blob = new Blob(recordedChunks, { type: 'video/webm' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `neurodiag_recording_${Date.now()}.webm`;
            a.click();
            URL.revokeObjectURL(url);
            stream.getTracks().forEach(track => track.stop());
        };
        
        mediaRecorder.start();
        btn.querySelector('span').textContent = 'Stop recording';
    } catch (err) {
        console.log('Recording cancelled or not supported:', err);
    }
});

// ========== USER LOGIN / LOGOUT ==========

// Avatar dropdown toggle
document.getElementById('user-avatar-btn').addEventListener('click', (e) => {
    e.stopPropagation();
    document.getElementById('user-dropdown').classList.toggle('hidden');
    // Close settings if open
    document.getElementById('settings-dropdown').classList.add('hidden');
});

// Close user dropdown on outside click
document.addEventListener('click', (e) => {
    const dd = document.getElementById('user-dropdown');
    const btn = document.getElementById('user-avatar-btn');
    if (!dd.contains(e.target) && !btn.contains(e.target)) {
        dd.classList.add('hidden');
    }
});

// Logout
document.getElementById('logout-btn').addEventListener('click', () => {
    document.getElementById('user-dropdown').classList.add('hidden');
    document.querySelector('.app-wrapper').style.display = 'none';
    document.getElementById('login-overlay').classList.remove('hidden');
});

// Login
document.getElementById('login-form').addEventListener('submit', (e) => {
    e.preventDefault();
    const username = document.getElementById('login-username').value.trim();
    const password = document.getElementById('login-password').value.trim();
    
    // Dummy validation
    if (username && password) {
        document.getElementById('login-overlay').classList.add('hidden');
        document.querySelector('.app-wrapper').style.display = '';
        
        // Update avatar with first letters
        const initials = username.substring(0, 2).toUpperCase();
        document.getElementById('user-avatar-btn').textContent = initials;
        document.getElementById('display-username').textContent = username;
    } else {
        alert('Please enter both username and password.');
    }
});
