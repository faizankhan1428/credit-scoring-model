/**
 * Credit Scoring Application - Frontend Logic
 * Handles API calls, GSAP animations, and Chart.js visualizations
 */

// Global variables
let featureImportanceChart = null;
let confusionMatrixChart = null;
let currentMetrics = null;

// Initialize application
document.addEventListener('DOMContentLoaded', function() {
    // Load metrics on page load
    loadMetrics();
    
    // Setup form submission
    document.getElementById('credit-form').addEventListener('submit', handleFormSubmit);
    
    // Initial animations
    animatePageLoad();
});

// GSAP Page Load Animations
function animatePageLoad() {
    gsap.from('nav', {
        y: -100,
        opacity: 0,
        duration: 1,
        ease: 'power3.out'
    });
    
    gsap.from('.metric-card', {
        y: 50,
        opacity: 0,
        duration: 0.8,
        stagger: 0.1,
        ease: 'power3.out',
        delay: 0.3
    });
    
    gsap.from('.glass-card', {
        y: 30,
        opacity: 0,
        duration: 0.8,
        stagger: 0.15,
        ease: 'power3.out',
        delay: 0.5
    });
}

// Section Navigation
function showSection(sectionName) {
    // Hide all sections
    const sections = ['dashboard', 'predictor', 'results'];
    sections.forEach(section => {
        const sectionEl = document.getElementById(`${section}-section`);
        if (sectionEl) {
            gsap.to(sectionEl, {
                opacity: 0,
                duration: 0.3,
                onComplete: () => {
                    sectionEl.classList.remove('section-visible');
                    sectionEl.classList.add('section-hidden');
                }
            });
        }
    });
    
    // Show selected section
    setTimeout(() => {
        const targetSection = document.getElementById(`${sectionName}-section`);
        if (targetSection) {
            targetSection.classList.remove('section-hidden');
            targetSection.classList.add('section-visible');
            
            gsap.fromTo(targetSection, 
                { opacity: 0, y: 20 },
                { opacity: 1, y: 0, duration: 0.5, ease: 'power3.out' }
            );
            
            // Animate cards in the section
            if (sectionName === 'dashboard') {
                gsap.from('.metric-card', {
                    y: 30,
                    opacity: 0,
                    duration: 0.6,
                    stagger: 0.1,
                    ease: 'power3.out',
                    delay: 0.2
                });
            }
        }
    }, 300);
}

// Load Model Metrics
async function loadMetrics() {
    try {
        const response = await fetch('/api/metrics');
        const data = await response.json();
        
        if (data.success) {
            currentMetrics = data;
            updateMetricsDisplay(data.metrics);
            createFeatureImportanceChart(data.feature_importance);
            createConfusionMatrixChart(data.metrics.confusion_matrix);
        }
    } catch (error) {
        console.error('Error loading metrics:', error);
    }
}

// Update Metrics Display
function updateMetricsDisplay(metrics) {
    // Animate metric values
    const metricsMap = {
        'metric-accuracy': metrics.accuracy,
        'metric-precision': metrics.precision,
        'metric-recall': metrics.recall,
        'metric-f1': metrics.f1_score,
        'metric-roc-auc': metrics.roc_auc
    };
    
    Object.entries(metricsMap).forEach(([id, value]) => {
        const element = document.getElementById(id);
        if (element) {
            animateValue(element, 0, value * 100, 1500, '%');
        }
    });
}

// Animate Number Counter
function animateValue(element, start, end, duration, suffix = '') {
    let startTimestamp = null;
    const step = (timestamp) => {
        if (!startTimestamp) startTimestamp = timestamp;
        const progress = Math.min((timestamp - startTimestamp) / duration, 1);
        const value = progress * (end - start) + start;
        element.textContent = (value / 100).toFixed(4) + suffix;
        if (progress < 1) {
            window.requestAnimationFrame(step);
        }
    };
    window.requestAnimationFrame(step);
}

// Create Feature Importance Chart
function createFeatureImportanceChart(featureImportance) {
    const ctx = document.getElementById('featureImportanceChart').getContext('2d');
    
    // Get top 10 features
    const sortedFeatures = Object.entries(featureImportance)
        .sort((a, b) => b[1] - a[1])
        .slice(0, 10);
    
    const labels = sortedFeatures.map(([name]) => name.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase()));
    const values = sortedFeatures.map(([, value]) => (value * 100).toFixed(2));
    
    if (featureImportanceChart) {
        featureImportanceChart.destroy();
    }
    
    featureImportanceChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Importance (%)',
                data: values,
                backgroundColor: [
                    'rgba(34, 197, 94, 0.8)',
                    'rgba(20, 184, 166, 0.8)',
                    'rgba(34, 197, 94, 0.6)',
                    'rgba(20, 184, 166, 0.6)',
                    'rgba(34, 197, 94, 0.4)',
                    'rgba(20, 184, 166, 0.4)',
                    'rgba(34, 197, 94, 0.3)',
                    'rgba(20, 184, 166, 0.3)',
                    'rgba(34, 197, 94, 0.2)',
                    'rgba(20, 184, 166, 0.2)'
                ],
                borderColor: [
                    'rgba(34, 197, 94, 1)',
                    'rgba(20, 184, 166, 1)',
                    'rgba(34, 197, 94, 1)',
                    'rgba(20, 184, 166, 1)',
                    'rgba(34, 197, 94, 1)',
                    'rgba(20, 184, 166, 1)',
                    'rgba(34, 197, 94, 1)',
                    'rgba(20, 184, 166, 1)',
                    'rgba(34, 197, 94, 1)',
                    'rgba(20, 184, 166, 1)'
                ],
                borderWidth: 2,
                borderRadius: 8
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            indexAxis: 'y',
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    backgroundColor: 'rgba(15, 23, 42, 0.9)',
                    padding: 12,
                    titleFont: { size: 14 },
                    bodyFont: { size: 13 },
                    cornerRadius: 8
                }
            },
            scales: {
                x: {
                    beginAtZero: true,
                    grid: {
                        color: 'rgba(226, 232, 240, 0.5)'
                    },
                    ticks: {
                        callback: function(value) {
                            return value + '%';
                        }
                    }
                },
                y: {
                    grid: {
                        display: false
                    },
                    ticks: {
                        font: {
                            size: 11
                        }
                    }
                }
            },
            animation: {
                duration: 1500,
                easing: 'easeOutQuart'
            }
        }
    });
}

// Create Confusion Matrix Chart
function createConfusionMatrixChart(confusionMatrix) {
    const ctx = document.getElementById('confusionMatrixChart').getContext('2d');
    
    if (confusionMatrixChart) {
        confusionMatrixChart.destroy();
    }
    
    confusionMatrixChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: ['Non-Default (Actual)', 'Default (Actual)'],
            datasets: [
                {
                    label: 'Predicted Non-Default',
                    data: [confusionMatrix[0][0], confusionMatrix[1][0]],
                    backgroundColor: 'rgba(34, 197, 94, 0.8)',
                    borderColor: 'rgba(34, 197, 94, 1)',
                    borderWidth: 2,
                    borderRadius: 8
                },
                {
                    label: 'Predicted Default',
                    data: [confusionMatrix[0][1], confusionMatrix[1][1]],
                    backgroundColor: 'rgba(20, 184, 166, 0.8)',
                    borderColor: 'rgba(20, 184, 166, 1)',
                    borderWidth: 2,
                    borderRadius: 8
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'top',
                    labels: {
                        usePointStyle: true,
                        padding: 20
                    }
                },
                tooltip: {
                    backgroundColor: 'rgba(15, 23, 42, 0.9)',
                    padding: 12,
                    cornerRadius: 8
                }
            },
            scales: {
                x: {
                    grid: {
                        display: false
                    }
                },
                y: {
                    beginAtZero: true,
                    grid: {
                        color: 'rgba(226, 232, 240, 0.5)'
                    }
                }
            },
            animation: {
                duration: 1500,
                easing: 'easeOutQuart'
            }
        }
    });
}

// Handle Form Submission
async function handleFormSubmit(event) {
    event.preventDefault();
    
    const formData = new FormData(event.target);
    const data = Object.fromEntries(formData.entries());
    
    // Convert numeric fields
    const numericFields = [
        'person_age', 'person_income', 'person_emp_length',
        'loan_amnt', 'loan_int_rate', 'loan_term_months',
        'loan_percent_income', 'cb_person_cred_hist_length',
        'open_accounts', 'credit_utilization_ratio',
        'past_delinquencies', 'other_debt'
    ];
    
    numericFields.forEach(field => {
        if (data[field]) {
            data[field] = parseFloat(data[field]);
        }
    });
    
    // Show loading state
    showSection('results');
    document.getElementById('loading-state').classList.remove('hidden');
    document.getElementById('results-content').classList.add('hidden');
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });
        
        const result = await response.json();
        
        if (result.success) {
            displayResults(result);
        } else {
            alert('Error: ' + result.error);
            showSection('predictor');
        }
    } catch (error) {
        console.error('Error:', error);
        alert('An error occurred. Please try again.');
        showSection('predictor');
    }
}

// Display Results
function displayResults(result) {
    // Hide loading, show results
    document.getElementById('loading-state').classList.add('hidden');
    document.getElementById('results-content').classList.remove('hidden');
    
    // Update credit score with animation
    const scoreDisplay = document.getElementById('credit-score-display');
    animateValue(scoreDisplay, 300, result.credit_score, 2000);
    
    // Update score gauge
    const scoreProgress = document.getElementById('score-progress');
    const circumference = 2 * Math.PI * 140;
    const progress = (result.credit_score - 300) / (850 - 300);
    const offset = circumference - (progress * circumference);
    scoreProgress.style.strokeDashoffset = offset;
    
    // Update risk tier
    const riskTierBadge = document.getElementById('risk-tier-badge');
    riskTierBadge.textContent = result.risk_tier;
    
    // Set risk tier color
    if (result.risk_tier === 'Low Risk') {
        riskTierBadge.className = 'inline-block px-6 py-3 rounded-full text-lg font-semibold bg-forest-100 text-forest-700';
    } else if (result.risk_tier === 'Medium Risk') {
        riskTierBadge.className = 'inline-block px-6 py-3 rounded-full text-lg font-semibold bg-yellow-100 text-yellow-700';
    } else {
        riskTierBadge.className = 'inline-block px-6 py-3 rounded-full text-lg font-semibold bg-red-100 text-red-700';
    }
    
    // Update default probability
    document.getElementById('default-probability').textContent = 
        (result.probability_default * 100).toFixed(2) + '%';
    
    // Update prediction
    const predictionResult = document.getElementById('prediction-result');
    predictionResult.textContent = result.prediction === 1 ? 'Default' : 'Non-Default';
    predictionResult.className = result.prediction === 1 ? 
        'font-semibold text-red-600' : 'font-semibold text-forest-600';
    
    // Display contributing factors
    displayContributingFactors(result.contributing_factors);
    
    // Generate recommendation
    generateRecommendation(result);
    
    // Animate results
    gsap.from('#results-content .glass-card', {
        y: 30,
        opacity: 0,
        duration: 0.8,
        stagger: 0.2,
        ease: 'power3.out'
    });
}

// Display Contributing Factors
function displayContributingFactors(factors) {
    const container = document.getElementById('factors-container');
    container.innerHTML = '';
    
    factors.forEach((factor, index) => {
        const factorEl = document.createElement('div');
        factorEl.className = 'factor-item';
        factorEl.innerHTML = `
            <div class="flex items-center justify-between mb-2">
                <span class="font-medium text-slate-700">${factor.feature}</span>
                <span class="text-sm text-slate-500">${(factor.importance * 100).toFixed(1)}% impact</span>
            </div>
            <div class="w-full bg-slate-200 rounded-full h-2">
                <div class="factor-bar h-2 rounded-full bg-gradient-to-r from-forest-500 to-mint-500" 
                     style="width: 0%" data-width="${factor.importance * 100}%"></div>
            </div>
            <div class="text-sm text-slate-500 mt-1">
                Value: ${factor.value.toFixed(2)} • ${factor.impact} risk
            </div>
        `;
        container.appendChild(factorEl);
    });
    
    // Animate factor bars
    setTimeout(() => {
        document.querySelectorAll('.factor-bar').forEach((bar, index) => {
            bar.style.width = bar.dataset.width;
        });
    }, 100);
}

// Generate Recommendation
function generateRecommendation(result) {
    const recommendationEl = document.getElementById('recommendation-text');
    let recommendation = '';
    
    if (result.risk_tier === 'Low Risk') {
        recommendation = 'Your credit profile is strong. Maintain your current financial habits and consider exploring favorable loan terms.';
    } else if (result.risk_tier === 'Medium Risk') {
        recommendation = 'Your credit profile shows moderate risk. Focus on reducing debt-to-income ratio and maintaining consistent payment history.';
    } else {
        recommendation = 'Your credit profile indicates higher risk. Prioritize reducing outstanding debt, improving payment history, and lowering credit utilization.';
    }
    
    recommendationEl.textContent = recommendation;
}
