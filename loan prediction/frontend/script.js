const API_BASE_URL = 'http://localhost:5000';

document.addEventListener('DOMContentLoaded', function() {
    // Check if user is logged in
    if (!localStorage.getItem('isLoggedIn')) {
        window.location.href = '/';
        return;
    }

    // Display welcome message
    const username = localStorage.getItem('username');
    document.getElementById('welcomeUser').textContent = `Welcome, ${username}!`;

    // Logout functionality
    document.getElementById('logoutBtn').addEventListener('click', function() {
        localStorage.removeItem('isLoggedIn');
        localStorage.removeItem('username');
        window.location.href = '/';
    });

    const form = document.getElementById('loanForm');
    const predictBtn = document.getElementById('predictBtn');
    const resultsDiv = document.getElementById('results');
    const loadingDiv = document.getElementById('loading');
    const errorDiv = document.getElementById('error');

    // Check API health on page load
    checkAPIHealth();

    form.addEventListener('submit', async function(e) {
        e.preventDefault();
        await predictLoanRisk();
    });

    async function checkAPIHealth() {
        try {
            const response = await fetch(`${API_BASE_URL}/health`);
            const data = await response.json();
            
            if (!data.model_loaded) {
                showError('⚠️ Model not loaded. Please run the ML training notebook first.');
            }
        } catch (error) {
            showError('❌ Cannot connect to API. Please ensure the backend server is running on port 5000.');
        }
    }

    async function predictLoanRisk() {
        // Hide previous results and errors
        hideAllMessages();
        showLoading();

        try {
            // Collect form data
            const formData = new FormData(form);
            const loanData = {
                loan_amount: parseFloat(formData.get('loan_amount')),
                annual_income: parseFloat(formData.get('annual_income')),
                interest_rate: parseFloat(formData.get('interest_rate')),
                dti: parseFloat(formData.get('dti')),
                emp_length: parseInt(formData.get('emp_length')),
                home_ownership: formData.get('home_ownership'),
                credit_score: parseFloat(formData.get('credit_score')),
                loan_purpose: formData.get('loan_purpose')
            };

            // Validate data
            if (!validateInputData(loanData)) {
                hideLoading();
                return;
            }

            // Make API call
            const response = await fetch(`${API_BASE_URL}/predict`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(loanData)
            });

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.error || 'Prediction failed');
            }

            // Display results
            displayResults(result);

        } catch (error) {
            console.error('Prediction error:', error);
            showError(`❌ Prediction failed: ${error.message}`);
        } finally {
            hideLoading();
        }
    }

    function validateInputData(data) {
        // Basic validation
        if (data.loan_amount < 1000 || data.loan_amount > 50000) {
            showError('Loan amount must be between $1,000 and $50,000');
            return false;
        }

        if (data.annual_income < 20000 || data.annual_income > 150000) {
            showError('Annual income must be between $20,000 and $150,000');
            return false;
        }

        if (data.interest_rate < 5 || data.interest_rate > 25) {
            showError('Interest rate must be between 5% and 25%');
            return false;
        }

        if (data.dti < 0.05 || data.dti > 0.8) {
            showError('Debt-to-income ratio must be between 0.05 and 0.8');
            return false;
        }

        if (data.credit_score < 300 || data.credit_score > 850) {
            showError('Credit score must be between 300 and 850');
            return false;
        }

        return true;
    }

    function displayResults(result) {
        const riskLevelDiv = document.getElementById('riskLevel');
        const riskProbabilityDiv = document.getElementById('riskProbability');
        const explanationDiv = document.getElementById('explanation');

        // Display risk level
        const riskLevel = result.risk_level.toLowerCase();
        riskLevelDiv.textContent = `${getRiskEmoji(riskLevel)} ${result.risk_level} Risk`;
        riskLevelDiv.className = `risk-level ${riskLevel}`;

        // Display probability
        const probabilityPercent = (result.predicted_probability * 100).toFixed(1);
        riskProbabilityDiv.textContent = `Default Probability: ${probabilityPercent}%`;

        // Display explanation
        explanationDiv.innerHTML = '';
        if (result.explanation && result.explanation.length > 0) {
            result.explanation.forEach(item => {
                const explanationItem = document.createElement('div');
                explanationItem.className = 'explanation-item';
                explanationItem.innerHTML = `
                    <span class="feature">${item.feature}</span>
                    <span class="importance">${(item.importance * 100).toFixed(1)}%</span>
                `;
                explanationDiv.appendChild(explanationItem);
            });
        } else {
            explanationDiv.innerHTML = '<p>Feature importance not available for this model.</p>';
        }

        // Show results
        resultsDiv.style.display = 'block';
        
        // Scroll to results
        resultsDiv.scrollIntoView({ behavior: 'smooth' });
    }

    function getRiskEmoji(riskLevel) {
        switch(riskLevel) {
            case 'low': return '✅';
            case 'medium': return '⚠️';
            case 'high': return '❌';
            default: return '❓';
        }
    }

    function showLoading() {
        loadingDiv.style.display = 'block';
        predictBtn.disabled = true;
        predictBtn.textContent = 'Analyzing...';
    }

    function hideLoading() {
        loadingDiv.style.display = 'none';
        predictBtn.disabled = false;
        predictBtn.textContent = '🔍 Predict Risk';
    }

    function showError(message) {
        errorDiv.textContent = message;
        errorDiv.style.display = 'block';
    }

    function hideAllMessages() {
        resultsDiv.style.display = 'none';
        errorDiv.style.display = 'none';
    }

    // Add sample data button for testing
    const sampleBtn = document.createElement('button');
    sampleBtn.type = 'button';
    sampleBtn.textContent = '📝 Fill Sample Data';
    sampleBtn.style.cssText = `
        width: 100%;
        background: #48bb78;
        color: white;
        border: none;
        padding: 10px;
        border-radius: 8px;
        font-size: 1rem;
        cursor: pointer;
        margin-bottom: 15px;
    `;
    
    sampleBtn.addEventListener('click', fillSampleData);
    form.insertBefore(sampleBtn, predictBtn);

    function fillSampleData() {
        document.getElementById('loan_amount').value = '25000';
        document.getElementById('annual_income').value = '45000';
        document.getElementById('interest_rate').value = '15.5';
        document.getElementById('dti').value = '0.45';
        document.getElementById('emp_length').value = '3';
        document.getElementById('home_ownership').value = 'RENT';
        document.getElementById('credit_score').value = '580';
        document.getElementById('loan_purpose').value = 'debt_consolidation';
    }
});