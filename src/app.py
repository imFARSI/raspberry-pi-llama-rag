import sys
from pathlib import Path
from flask import Flask, render_template, request, jsonify

# Ensure src is in the path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from query_rag import RAGSystem

app = Flask(__name__, template_folder='../templates', static_folder='../static')

import os
# Protect LLaMA's Threading from PyTorch's OpenBLAS contamination
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

# Initialize RAG globally
print("Initializing the AI backend... Please wait!")
rag = RAGSystem()
rag.load_llm()
print("Backend is ready to serve!")

@app.route('/')
def index():
    return render_template('index.html')

from flask import Response, stream_with_context
import json

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    question = data.get("question", "")
    use_rag = data.get("use_rag", True)
    
    if not question:
        return jsonify({"error": "No question provided"}), 400
        
    def stream_response():
        try:
            retrieval_time_ms = 0
            chunks = []
            
            # 1. Retrieval Phase
            if use_rag:
                chunks, rt = rag.retrieve(question)
                retrieval_time_ms = rt * 1000
                
            yield json.dumps({"type": "retrieval", "retrieval_time_ms": retrieval_time_ms}) + "\n"
            
            # 2. Generation Phase (yields word by word)
            for chunk_data in rag.generate_stream(question, chunks, use_rag=use_rag):
                yield json.dumps(chunk_data) + "\n"
                
        except GeneratorExit:
            # Reached if the user presses STOP on frontend and disconnects
            print("Generation aborted by user.")
        except Exception as e:
            yield json.dumps({"type": "error", "error": str(e)}) + "\n"

    return Response(stream_with_context(stream_response()), mimetype='application/x-ndjson')

if __name__ == '__main__':
    # Auto-open browser
    import threading
    import webbrowser
    def open_browser():
        webbrowser.open("http://127.0.0.1:5000")
    
    threading.Timer(2.0, open_browser).start()
    
    # Run securely on localhost, explicitly disabling threading to fix CPU contention on Pi!
    app.run(host='127.0.0.1', port=5000, debug=False, threaded=False)
