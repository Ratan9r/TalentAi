"""
CodeRefine AI - Professional Code Refinement Platform
Integrated with Groq AI for Analysis, Refactoring, and Chat
Features: LeetCode-style UI, Dark/Light Mode, Voice Assistant
"""

import os
import json
import requests
from flask import Flask, render_template_string, request, jsonify
from functools import wraps
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'coderefine-secret-key-2024-change-in-production')

# --- CONFIGURATION ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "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")
GROQ_MODEL = "llama-3.3-70b-versatile"
MAX_CODE_LENGTH = 50000  # Prevent extremely large payloads

# --- ERROR HANDLERS ---
def handle_errors(f):
    """Decorator for consistent error handling"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except Exception as e:
            logger.error(f"Error in {f.__name__}: {str(e)}")
            return jsonify({"error": str(e)}), 500
    return decorated_function

# --- AI ENGINE ---
class GroqEngine:
    """Handles all interactions with Groq API"""
    
    def __init__(self, api_key):
        self.api_key = api_key.strip() if api_key else ""
        self.api_url = "https://api.groq.com/openai/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
    def _call_groq(self, messages, json_mode=False, max_retries=2):
        """Helper to send requests to Groq with retry logic"""
        payload = {
            "model": GROQ_MODEL,
            "messages": messages,
            "temperature": 0.5,
            "max_tokens": 4096
        }
        
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    self.api_url, 
                    headers=self.headers, 
                    json=payload,
                    timeout=30
                )
                response.raise_for_status()
                content = response.json()['choices'][0]['message']['content']
                return content
                
            except requests.exceptions.HTTPError as e:
                logger.error(f"Groq API HTTP Error (attempt {attempt + 1}): {e}")
                if response.status_code == 400:
                    logger.error(f"API Response: {response.text}")
                if attempt == max_retries - 1:
                    return None
                    
            except requests.exceptions.Timeout:
                logger.error(f"Groq API Timeout (attempt {attempt + 1})")
                if attempt == max_retries - 1:
                    return None
                    
            except Exception as e:
                logger.error(f"Unexpected Error: {e}")
                return None
        
        return None
    
    def analyze_code(self, code, language, level):
        """Analyzes code quality, security, and complexity"""
        system_prompt = f"""You are a senior {language} engineer. Analyze the provided code for a {level} level context.

Return ONLY a valid JSON object with this exact structure (no markdown, no extra text):
{{
  "scores": {{
    "quality": 75,
    "optimization": 80,
    "security": 85,
    "readability": 70
  }},
  "complexity": {{
    "time_before": "O(n)",
    "time_after": "O(n)",
    "space_before": "O(n)",
    "space_after": "O(1)"
  }},
  "issues": [
    {{
      "severity": "medium",
      "title": "Issue title",
      "description": "Detailed description"
    }}
  ]
}}

Provide realistic scores (0-100) and complexity analysis."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Analyze this {language} code:\n\n{code}"}
        ]
        
        result = self._call_groq(messages, json_mode=True)
        
        if not result:
            return self._get_fallback_analysis()
        
        try:
            # Clean the result - remove markdown code blocks if present
            cleaned = result.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
            
            parsed = json.loads(cleaned)
            
            # Validate structure
            if not all(k in parsed for k in ["scores", "complexity", "issues"]):
                raise ValueError("Missing required keys")
            
            return parsed
            
        except (json.JSONDecodeError, ValueError) as e:
            logger.error(f"Failed to parse analysis result: {e}")
            logger.error(f"Raw result: {result}")
            return self._get_fallback_analysis()
    
    def refactor_code(self, code, language, level):
        """Refactors code based on the selected level"""
        system_prompt = f"""You are an elite {language} coding expert. Refactor this code for {level} level context.

Context Guidelines:
- Beginner: Clarity, educational comments, simplicity
- Interview: Correct algorithms, edge cases, clean structure
- Competitive: Execution speed, fast I/O, memory efficiency
- Production: Maintainability, logging, error handling, modularity
- Security: Defensive programming, input validation

Return ONLY a valid JSON object (no markdown, no extra text):
{{
  "refined_code": "# Your refactored code here",
  "thinking_process": [
    "Step 1: Analyzed complexity",
    "Step 2: Optimized algorithm",
    "Step 3: Added error handling"
  ],
  "improvements": [
    "Reduced time complexity from O(n²) to O(n)",
    "Added input validation",
    "Improved variable naming"
  ]
}}"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Refactor this {language} code:\n\n{code}"}
        ]
        
        result = self._call_groq(messages, json_mode=True)
        
        if not result:
            return {
                "refined_code": "# Error: Could not generate refactored code. Please try again.",
                "thinking_process": ["Failed to connect to AI service"],
                "improvements": []
            }
        
        try:
            # Clean the result
            cleaned = result.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
            
            parsed = json.loads(cleaned)
            return parsed
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse refactor result: {e}")
            return {
                "refined_code": f"# Original code (refactoring failed)\n{code}",
                "thinking_process": ["Error: Could not parse AI response"],
                "improvements": []
            }
    
    def generate_edge_cases(self, code, language):
        """Generates test cases"""
        system_prompt = f"""Generate 5 critical edge cases for this {language} code.

Return ONLY a valid JSON object (no markdown, no extra text):
{{
  "edge_cases": [
    {{
      "input": "[]",
      "expected": "[]",
      "reason": "Empty input array"
    }},
    {{
      "input": "[1]",
      "expected": "[2]",
      "reason": "Single element"
    }}
  ]
}}"""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Generate edge cases for:\n\n{code}"}
        ]
        
        result = self._call_groq(messages, json_mode=True)
        
        if not result:
            return []
        
        try:
            # Clean the result
            cleaned = result.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()
            
            parsed = json.loads(cleaned)
            return parsed.get('edge_cases', [])
            
        except json.JSONDecodeError:
            logger.error("Failed to parse edge cases")
            return []
    
    def chat_response(self, message, code, context):
        """Chatbot logic"""
        code_snippet = code[:500] + "..." if len(code) > 500 else code
        
        system_prompt = f"""You are a friendly AI Code Mentor assistant.

The user is working with this code:
{code_snippet}

Previous analysis context: {json.dumps(context.get('complexity', {})) if context else 'None'}

Provide helpful, concise answers about code quality, optimization, debugging, or general programming questions."""

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message}
        ]
        
        result = self._call_groq(messages, json_mode=False)
        return result if result else "I'm having trouble connecting right now. Please try again."
    
    def _get_fallback_analysis(self):
        """Fallback response when API fails"""
        return {
            "scores": {
                "quality": 50,
                "optimization": 50,
                "security": 50,
                "readability": 50
            },
            "complexity": {
                "time_before": "Unknown",
                "time_after": "Unknown",
                "space_before": "Unknown",
                "space_after": "Unknown"
            },
            "issues": [{
                "severity": "medium",
                "title": "Analysis Unavailable",
                "description": "Could not analyze code due to API error. Please check your connection and try again."
            }]
        }

# Initialize Engine
groq_engine = GroqEngine(GROQ_API_KEY)

# --- HTML TEMPLATE ---
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CodeRefine AI - Professional Code Analysis</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        :root {
            --bg-primary: #0a0a0a;
            --bg-secondary: #1a1a1a;
            --bg-tertiary: #2a2a2a;
            --text-primary: #ffffff;
            --text-secondary: #a0a0a0;
            --accent: #3b82f6;
            --accent-hover: #2563eb;
            --border: #3a3a3a;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
        }
        
        body.light-mode {
            --bg-primary: #ffffff;
            --bg-secondary: #f5f5f5;
            --bg-tertiary: #e5e5e5;
            --text-primary: #000000;
            --text-secondary: #666666;
            --border: #d0d0d0;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            line-height: 1.6;
        }
        
        .navbar {
            background: var(--bg-secondary);
            padding: 1rem 2rem;
            border-bottom: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .logo {
            font-size: 1.5rem;
            font-weight: bold;
            background: linear-gradient(135deg, var(--accent), #8b5cf6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        
        .nav-controls {
            display: flex;
            gap: 1rem;
            align-items: center;
        }
        
        .btn {
            padding: 0.5rem 1rem;
            border: none;
            border-radius: 0.5rem;
            cursor: pointer;
            font-size: 0.9rem;
            transition: all 0.3s;
            background: var(--bg-tertiary);
            color: var(--text-primary);
        }
        
        .btn:hover {
            opacity: 0.8;
            transform: translateY(-2px);
        }
        
        .btn-primary {
            background: var(--accent);
            color: white;
        }
        
        .btn-primary:hover {
            background: var(--accent-hover);
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 2rem;
        }
        
        .workspace {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 2rem;
            margin-top: 2rem;
        }
        
        .panel {
            background: var(--bg-secondary);
            border-radius: 0.5rem;
            padding: 1.5rem;
            border: 1px solid var(--border);
        }
        
        .panel-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 1rem;
            padding-bottom: 0.5rem;
            border-bottom: 1px solid var(--border);
        }
        
        .panel-title {
            font-size: 1.2rem;
            font-weight: 600;
        }
        
        .editor-container {
            position: relative;
        }
        
        textarea {
            width: 100%;
            min-height: 400px;
            background: var(--bg-tertiary);
            color: var(--text-primary);
            border: 1px solid var(--border);
            border-radius: 0.5rem;
            padding: 1rem;
            font-family: 'Courier New', monospace;
            font-size: 0.9rem;
            resize: vertical;
        }
        
        .controls {
            display: flex;
            gap: 1rem;
            margin-top: 1rem;
            flex-wrap: wrap;
        }
        
        select {
            padding: 0.5rem;
            border-radius: 0.5rem;
            background: var(--bg-tertiary);
            color: var(--text-primary);
            border: 1px solid var(--border);
        }
        
        .metrics {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 1rem;
            margin: 1rem 0;
        }
        
        .metric-card {
            background: var(--bg-tertiary);
            padding: 1rem;
            border-radius: 0.5rem;
            text-align: center;
        }
        
        .metric-value {
            font-size: 2rem;
            font-weight: bold;
            color: var(--accent);
        }
        
        .metric-label {
            font-size: 0.8rem;
            color: var(--text-secondary);
            margin-top: 0.5rem;
        }
        
        .complexity-box {
            background: var(--bg-tertiary);
            padding: 1rem;
            border-radius: 0.5rem;
            margin: 1rem 0;
        }
        
        .complexity-row {
            display: flex;
            justify-content: space-between;
            padding: 0.5rem 0;
        }
        
        .issues-list {
            margin-top: 1rem;
        }
        
        .issue-item {
            background: var(--bg-tertiary);
            padding: 1rem;
            border-radius: 0.5rem;
            margin-bottom: 0.5rem;
            border-left: 3px solid var(--warning);
        }
        
        .issue-item.high {
            border-left-color: var(--danger);
        }
        
        .issue-item.low {
            border-left-color: var(--success);
        }
        
        .chat-container {
            display: flex;
            flex-direction: column;
            height: 400px;
        }
        
        .chat-messages {
            flex: 1;
            overflow-y: auto;
            padding: 1rem;
            background: var(--bg-tertiary);
            border-radius: 0.5rem;
            margin-bottom: 1rem;
        }
        
        .chat-message {
            margin-bottom: 1rem;
            padding: 0.75rem;
            border-radius: 0.5rem;
            background: var(--bg-secondary);
        }
        
        .chat-input-container {
            display: flex;
            gap: 0.5rem;
        }
        
        .chat-input {
            flex: 1;
            padding: 0.75rem;
            border-radius: 0.5rem;
            background: var(--bg-tertiary);
            color: var(--text-primary);
            border: 1px solid var(--border);
        }
        
        .loading {
            display: none;
            text-align: center;
            padding: 1rem;
            color: var(--text-secondary);
        }
        
        .loading.active {
            display: block;
        }
        
        @media (max-width: 768px) {
            .workspace {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <nav class="navbar">
        <div class="logo">&lt;/&gt; CodeRefine AI</div>
        <div class="nav-controls">
            <button class="btn" onclick="toggleTheme()">☀️</button>
            <button class="btn" onclick="toggleVoice()">🎤 Voice</button>
        </div>
    </nav>
    
    <div class="container">
        <h1>Code Analysis Workspace</h1>
        
        <div class="workspace">
            <!-- Left Panel: Code Editor -->
            <div class="panel">
                <div class="panel-header">
                    <h2 class="panel-title">Code Editor</h2>
                    <span id="level-badge">Beginner</span>
                </div>
                
                <div class="editor-container">
                    <textarea id="code-editor" placeholder="Paste your code here...">def process_data(data):
    # This is a sample function
    res = []
    for i in range(len(data)):
        if data[i] > 0:
            res.append(data[i] * 2)
    return res

print(process_data([1, -2, 3, 0]))</textarea>
                </div>
                
                <div class="controls">
                    <select id="level-select">
                        <option value="Beginner">Beginner</option>
                        <option value="Interview">Interview</option>
                        <option value="Competitive">Competitive</option>
                        <option value="Production">Production</option>
                        <option value="Security">Security</option>
                    </select>
                    
                    <select id="lang-select">
                        <option value="Python">Python</option>
                        <option value="JavaScript">JavaScript</option>
                        <option value="Java">Java</option>
                        <option value="C++">C++</option>
                    </select>
                    
                    <button class="btn btn-primary" onclick="runAnalysis()">🔍 Run AI Analysis</button>
                    <button class="btn" onclick="generateEdgeCases()">🧪 Generate Edge Cases</button>
                </div>
                
                <div id="edge-cases-container" style="margin-top: 1rem; display: none;">
                    <h3>Edge Cases</h3>
                    <div id="edge-cases-list"></div>
                </div>
            </div>
            
            <!-- Right Panel: Analysis & Results -->
            <div class="panel">
                <div class="panel-header">
                    <h2 class="panel-title">Analysis & Refactor</h2>
                </div>
                
                <div class="loading" id="loading">
                    🤖 Groq AI is analyzing your code...
                </div>
                
                <div class="metrics">
                    <div class="metric-card">
                        <div class="metric-value" id="quality-score">--</div>
                        <div class="metric-label">Quality</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value" id="optimization-score">--</div>
                        <div class="metric-label">Speed</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value" id="security-score">--</div>
                        <div class="metric-label">Security</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value" id="readability-score">--</div>
                        <div class="metric-label">Clean</div>
                    </div>
                </div>
                
                <div class="complexity-box">
                    <h3>Complexity Analysis</h3>
                    <div class="complexity-row">
                        <span>Time Complexity:</span>
                        <span id="time-complexity">? → ?</span>
                    </div>
                    <div class="complexity-row">
                        <span>Space Complexity:</span>
                        <span id="space-complexity">? → ?</span>
                    </div>
                </div>
                
                <div>
                    <h3>Refined Code</h3>
                    <textarea id="refined-code" readonly style="min-height: 200px;">Run analysis to see refined code...</textarea>
                </div>
                
                <div class="issues-list">
                    <h3>Detected Issues</h3>
                    <div id="issues-container">
                        <p style="color: var(--text-secondary);">Run analysis to detect issues.</p>
                    </div>
                </div>
            </div>
        </div>
        
        <!-- Chat Panel -->
        <div class="panel" style="margin-top: 2rem;">
            <div class="panel-header">
                <h2 class="panel-title">AI Mentor</h2>
                <span>🤖</span>
            </div>
            
            <div class="chat-container">
                <div class="chat-messages" id="chat-messages">
                    <div class="chat-message">
                        <strong>AI:</strong> Hello! I'm powered by Groq Llama 3.3. Ask me anything about your code.
                    </div>
                </div>
                
                <div class="chat-input-container">
                    <input type="text" class="chat-input" id="chat-input" placeholder="Ask about your code...">
                    <button class="btn btn-primary" onclick="sendChat()">Send</button>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        let currentContext = {};
        
        function toggleTheme() {
            document.body.classList.toggle('light-mode');
        }
        
        function toggleVoice() {
            alert('Voice feature coming soon!');
        }
        
        async function runAnalysis() {
            const code = document.getElementById('code-editor').value;
            const language = document.getElementById('lang-select').value;
            const level = document.getElementById('level-select').value;
            
            if (!code.trim()) {
                alert('Please enter some code first!');
                return;
            }
            
            document.getElementById('loading').classList.add('active');
            
            try {
                const response = await fetch('/api/refine', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ code, language, level })
                });
                
                const data = await response.json();
                
                if (data.error) {
                    alert('Error: ' + data.error);
                    return;
                }
                
                // Update metrics
                document.getElementById('quality-score').textContent = data.scores.quality || '--';
                document.getElementById('optimization-score').textContent = data.scores.optimization || '--';
                document.getElementById('security-score').textContent = data.scores.security || '--';
                document.getElementById('readability-score').textContent = data.scores.readability || '--';
                
                // Update complexity
                document.getElementById('time-complexity').textContent = 
                    `${data.complexity.time_before} → ${data.complexity.time_after}`;
                document.getElementById('space-complexity').textContent = 
                    `${data.complexity.space_before} → ${data.complexity.space_after}`;
                
                // Update refined code
                document.getElementById('refined-code').value = data.refined_code || 'No refinement available';
                
                // Update issues
                const issuesContainer = document.getElementById('issues-container');
                if (data.issues && data.issues.length > 0) {
                    issuesContainer.innerHTML = data.issues.map(issue => `
                        <div class="issue-item ${issue.severity}">
                            <strong>${issue.title}</strong>
                            <p style="margin-top: 0.5rem; color: var(--text-secondary);">${issue.description}</p>
                        </div>
                    `).join('');
                } else {
                    issuesContainer.innerHTML = '<p style="color: var(--success);">✓ No issues detected!</p>';
                }
                
                currentContext = data;
                
            } catch (error) {
                alert('Error connecting to server: ' + error.message);
            } finally {
                document.getElementById('loading').classList.remove('active');
            }
        }
        
        async function generateEdgeCases() {
            const code = document.getElementById('code-editor').value;
            const language = document.getElementById('lang-select').value;
            
            if (!code.trim()) {
                alert('Please enter some code first!');
                return;
            }
            
            try {
                const response = await fetch('/api/edge-cases', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({ code, language })
                });
                
                const data = await response.json();
                
                const container = document.getElementById('edge-cases-container');
                const list = document.getElementById('edge-cases-list');
                
                if (data.cases && data.cases.length > 0) {
                    list.innerHTML = data.cases.map((test, i) => `
                        <div class="issue-item low" style="margin-top: 0.5rem;">
                            <strong>Test ${i + 1}: ${test.reason}</strong>
                            <p style="margin-top: 0.5rem;"><strong>Input:</strong> ${test.input}</p>
                            <p><strong>Expected:</strong> ${test.expected}</p>
                        </div>
                    `).join('');
                    container.style.display = 'block';
                } else {
                    alert('Could not generate edge cases. Try running analysis first.');
                }
                
            } catch (error) {
                alert('Error: ' + error.message);
            }
        }
        
        async function sendChat() {
            const input = document.getElementById('chat-input');
            const message = input.value.trim();
            
            if (!message) return;
            
            const messagesContainer = document.getElementById('chat-messages');
            
            // Add user message
            messagesContainer.innerHTML += `
                <div class="chat-message">
                    <strong>You:</strong> ${message}
                </div>
            `;
            
            input.value = '';
            
            try {
                const response = await fetch('/api/chat', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({
                        message,
                        code: document.getElementById('code-editor').value,
                        context: currentContext
                    })
                });
                
                const data = await response.json();
                
                messagesContainer.innerHTML += `
                    <div class="chat-message">
                        <strong>AI:</strong> ${data.response || 'Sorry, I could not process that.'}
                    </div>
                `;
                
                messagesContainer.scrollTop = messagesContainer.scrollHeight;
                
            } catch (error) {
                messagesContainer.innerHTML += `
                    <div class="chat-message">
                        <strong>AI:</strong> Error: ${error.message}
                    </div>
                `;
            }
        }
        
        // Allow Enter key to send chat
        document.getElementById('chat-input').addEventListener('keypress', function(e) {
            if (e.key === 'Enter') {
                sendChat();
            }
        });
        
        // Update level badge
        document.getElementById('level-select').addEventListener('change', function(e) {
            document.getElementById('level-badge').textContent = e.target.value;
        });
    </script>
</body>
</html>"""

# --- ROUTES ---
@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/refine', methods=['POST'])
@handle_errors
def api_refine():
    data = request.json
    
    if not data:
        return jsonify({"error": "No data provided"}), 400
    
    code = data.get('code', '').strip()
    lang = data.get('language', 'Python')
    level = data.get('level', 'Beginner')
    
    if not code:
        return jsonify({"error": "No code provided"}), 400
    
    if len(code) > MAX_CODE_LENGTH:
        return jsonify({"error": "Code is too long"}), 400
    
    # Run analysis and refactoring
    analysis = groq_engine.analyze_code(code, lang, level)
    refactor = groq_engine.refactor_code(code, lang, level)
    
    return jsonify({
        "scores": analysis.get('scores', {}),
        "complexity": analysis.get('complexity', {}),
        "issues": analysis.get('issues', []),
        "refined_code": refactor.get('refined_code', ""),
        "thinking": refactor.get('thinking_process', [])
    })

@app.route('/api/edge-cases', methods=['POST'])
@handle_errors
def api_edge():
    data = request.json
    
    if not data:
        return jsonify({"error": "No data provided"}), 400
    
    code = data.get('code', '').strip()
    lang = data.get('language', 'Python')
    
    if not code:
        return jsonify({"error": "No code provided"}), 400
    
    cases = groq_engine.generate_edge_cases(code, lang)
    return jsonify({"cases": cases})

@app.route('/api/chat', methods=['POST'])
@handle_errors
def api_chat():
    data = request.json
    
    if not data:
        return jsonify({"error": "No data provided"}), 400
    
    message = data.get('message', '').strip()
    code = data.get('code', '')
    context = data.get('context', {})
    
    if not message:
        return jsonify({"error": "No message provided"}), 400
    
    resp = groq_engine.chat_response(message, code, context)
    return jsonify({"response": resp})

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    if not GROQ_API_KEY or GROQ_API_KEY == "":
        logger.warning("⚠️  GROQ_API_KEY not set! Please set it as an environment variable.")
    else:
        logger.info(f"🔑 Groq API Key: {GROQ_API_KEY[:8]}...{GROQ_API_KEY[-4:]}")
    
    logger.info("🚀 CodeRefine AI Pro Started on http://localhost:5000")
    app.run(debug=True, port=5000, host='0.0.0.0')