import os
import sys
import subprocess
import time
import webbrowser
import argparse

def check_dependencies():
    """
    Validates that essential dependencies are present in the python context.
    """
    print("[*] Running Voice Guard System Diagnostics...")
    try:
        import fastapi
        import uvicorn
        import librosa
        import numpy
        import scipy
        import soundfile
        print("  [✓] Python dependencies verified successfully.")
    except ImportError as e:
        print(f"  [✗] Missing Python dependency: {e}")
        print("      Please run: pip install fastapi uvicorn librosa soundfile python-multipart")
        sys.exit(1)

def run_production_server():
    """
    Runs the production FastAPI server which hosts the API and the pre-compiled React bundle.
    """
    import uvicorn
    
    print("\n" + "="*60)
    print("      VOICE GUARD SECURITY MONITORING SYSTEM GATEWAY  ")
    print("="*60)
    print("[*] Starting FastAPI Server on http://127.0.0.1:8000")
    print("[*] Serving pre-compiled React Frontend static dashboard...")
    
    # Auto-open browser after 2 seconds
    def open_browser():
        time.sleep(2.0)
        print("[*] Launching Forensic Dashboard in browser...")
        webbrowser.open("http://127.0.0.1:8000")
        
    import threading
    threading.Thread(target=open_browser, daemon=True).start()
    
    # Start uvicorn server (main loop)
    uvicorn.run("services.api_gateway.main:app", host="127.0.0.1", port=8000, log_level="info")

def run_development_servers():
    """
    Launches FastAPI on port 8000 and the React Vite development server on port 5173.
    """
    print("\n" + "="*60)
    print("      VOICE GUARD - ACTIVE DEVELOPMENT MODE           ")
    print("="*60)
    
    node_dir = "C:\\Users\\Students\\AppData\\Local\\Microsoft\\WinGet\\Packages\\OpenJS.NodeJS.LTS_Microsoft.Winget.Source_8wekyb3d8bbwe\\node-v24.19.0-win-x64"
    npm_path = os.path.join(node_dir, "npm.cmd")
    
    if not os.path.exists(npm_path):
        print(f"  [✗] Could not find npm.cmd at path: {npm_path}")
        print("      Falling back to production mode.")
        run_production_server()
        return
        
    print("[*] Pre-pending Node.js location to environment path...")
    env = os.environ.copy()
    env["PATH"] = node_dir + os.pathsep + env.get("PATH", "")
    
    # Start backend server
    print("[*] Launching FastAPI Backend on http://127.0.0.1:8000...")
    backend_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "services.api_gateway.main:app", "--host", "127.0.0.1", "--port", "8000"],
        env=env
    )
    
    # Start React dev server
    print("[*] Launching React Dev Server on http://127.0.0.1:5173...")
    frontend_proc = subprocess.Popen(
        [npm_path, "run", "dev"],
        cwd=os.path.join(os.getcwd(), "client", "admin-dashboard"),
        env=env
    )
    
    # Open browser
    time.sleep(2.5)
    print("[*] Launching Dashboard in browser...")
    webbrowser.open("http://127.0.0.1:5173")
    
    try:
        # Keep processes running
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[*] Terminating development servers...")
        backend_proc.terminate()
        frontend_proc.terminate()
        backend_proc.wait()
        frontend_proc.wait()
        print("[*] Clean exit completed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Voice Guard Launcher Script")
    parser.add_argument("--dev", action="store_true", help="Launch in hot-reloading development mode (FastAPI + Vite)")
    args = parser.parse_args()
    
    # Configure path references
    sys.path.append(os.getcwd())
    
    check_dependencies()
    
    # Run database migrations/initialization
    from services.api_gateway.db import DatabaseManager
    DatabaseManager()
    
    if args.dev:
        run_development_servers()
    else:
        # Check if precompiled React bundle exists
        build_dir = os.path.join("client", "admin-dashboard", "dist")
        if not os.path.exists(build_dir):
            print("[!] Pre-compiled frontend build not found at client/admin-dashboard/dist.")
            print("[!] Attempting to trigger build compilation first...")
            node_dir = "C:\\Users\\Students\\AppData\\Local\\Microsoft\\WinGet\\Packages\\OpenJS.NodeJS.LTS_Microsoft.Winget.Source_8wekyb3d8bbwe\\node-v24.19.0-win-x64"
            npm_path = os.path.join(node_dir, "npm.cmd")
            if os.path.exists(npm_path):
                env = os.environ.copy()
                env["PATH"] = node_dir + os.pathsep + env.get("PATH", "")
                subprocess.run([npm_path, "run", "build"], cwd=os.path.join("client", "admin-dashboard"), env=env)
            else:
                print("  [✗] NPM compilation utility missing. Please run in --dev mode or build compiled code manually.")
                sys.exit(1)
                
        run_production_server()
