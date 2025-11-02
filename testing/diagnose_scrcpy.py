"""
Diagnostic script to test scrcpy manually
"""

import subprocess
import time
import sys

def test_basic_scrcpy():
    """Test if scrcpy can launch at all"""
    print("="*70)
    print("TEST 1: Basic scrcpy launch")
    print("="*70)
    
    cmd = [
        'scrcpy',
        '--serial', '127.0.0.1:5555',
        '--max-size', '1280',
        '--no-audio'
    ]
    
    print(f"Command: {' '.join(cmd)}")
    print("\nLaunching scrcpy (you should see a window)...")
    print("Press Ctrl+C to stop\n")
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        
        # Wait a bit
        time.sleep(5)
        
        if process.poll() is None:
            print("✅ Scrcpy is running!")
            print("   Can you see the window? (y/n): ", end='')
            
            # Wait for user confirmation
            time.sleep(10)
            process.terminate()
            process.wait()
            
        else:
            print("❌ Scrcpy process died immediately")
            stdout, stderr = process.communicate()
            print("\nSTDOUT:")
            print(stdout.decode())
            print("\nSTDERR:")
            print(stderr.decode())
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    
    return True


def test_scrcpy_with_options():
    """Test scrcpy with our specific options"""
    print("\n" + "="*70)
    print("TEST 2: Scrcpy with bot options")
    print("="*70)
    
    cmd = [
        'scrcpy',
        '--serial', '127.0.0.1:5555',
        '--max-fps', '60',
        '--max-size', '1280',
        '--video-codec=h264',
        '--video-bit-rate', '8000000',
        '--no-audio',
        '--always-on-top',
        '--window-title', 'ClashRoyaleBot',
        '--window-borderless',
        '--verbosity=error'
    ]
    
    print(f"Command: {' '.join(cmd)}")
    print("\nLaunching scrcpy...")
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        
        # Monitor process
        for i in range(10):
            if process.poll() is not None:
                print(f"❌ Process died after {i} seconds")
                stdout, stderr = process.communicate()
                print("\nSTDOUT:")
                print(stdout.decode())
                print("\nSTDERR:")
                print(stderr.decode())
                return False
            
            print(f"  {i+1}s - Process alive: {process.poll() is None}")
            time.sleep(1)
        
        print("✅ Process running successfully for 10 seconds")
        process.terminate()
        process.wait()
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_minimal_scrcpy():
    """Test absolute minimal scrcpy command"""
    print("\n" + "="*70)
    print("TEST 3: Minimal scrcpy command")
    print("="*70)
    
    cmd = ['scrcpy', '--serial', '127.0.0.1:5555']
    
    print(f"Command: {' '.join(cmd)}")
    print("\nLaunching...")
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        
        time.sleep(5)
        
        if process.poll() is None:
            print("✅ Minimal command works!")
            process.terminate()
            process.wait()
            return True
        else:
            print("❌ Even minimal command fails")
            stdout, stderr = process.communicate()
            print("\nSTDOUT:")
            print(stdout.decode())
            print("\nSTDERR:")
            print(stderr.decode())
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def check_stderr_realtime():
    """Check stderr output in real-time"""
    print("\n" + "="*70)
    print("TEST 4: Real-time stderr monitoring")
    print("="*70)
    
    cmd = [
        'scrcpy',
        '--serial', '127.0.0.1:5555',
        '--max-size', '1280',
        '--no-audio',
        '--verbosity=debug'  # Get verbose output
    ]
    
    print(f"Command: {' '.join(cmd)}")
    print("\nMonitoring stderr for 10 seconds...\n")
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True
        )
        
        import select
        start_time = time.time()
        
        while time.time() - start_time < 10:
            # Check if process died
            if process.poll() is not None:
                print("\n❌ Process died!")
                # Read remaining output
                remaining_stderr = process.stderr.read()
                if remaining_stderr:
                    print("Remaining stderr:")
                    print(remaining_stderr)
                break
            
            # Read stderr with timeout (macOS compatible way)
            import threading
            
            def read_stderr():
                try:
                    line = process.stderr.readline()
                    if line:
                        print(f"[STDERR] {line.rstrip()}")
                except:
                    pass
            
            thread = threading.Thread(target=read_stderr)
            thread.daemon = True
            thread.start()
            thread.join(timeout=0.1)
            
            time.sleep(0.1)
        
        if process.poll() is None:
            print("\n✅ Process survived 10 seconds")
            process.terminate()
            process.wait()
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("\n🔍 Scrcpy Diagnostic Tool\n")
    
    print("This will run 4 tests to diagnose scrcpy issues:")
    print("  1. Basic scrcpy launch")
    print("  2. Scrcpy with bot options")
    print("  3. Minimal command test")
    print("  4. Real-time error monitoring")
    
    input("\nPress Enter to start...")
    
    # Run tests
    results = []
    
    # Test 3 first (simplest)
    results.append(("Minimal command", test_minimal_scrcpy()))
    
    # Test 1
    # results.append(("Basic launch", test_basic_scrcpy()))
    
    # Test 2
    results.append(("Bot options", test_scrcpy_with_options()))
    
    # Test 4
    check_stderr_realtime()
    
    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    for test_name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name:30s} {status}")
    
    print("\n" + "="*70)
    print("NEXT STEPS")
    print("="*70)
    
    if all(r[1] for r in results):
        print("✅ All tests passed! Scrcpy is working.")
        print("   The issue may be in how we're using it from Python.")
    else:
        print("❌ Some tests failed. Possible issues:")
        print("   1. BlueStacks ADB not properly connected")
        print("   2. Screen busy or locked")
        print("   3. Scrcpy version compatibility")
        print("   4. Missing dependencies")
        print("\nTry these:")
        print("   - Restart BlueStacks")
        print("   - Run: adb kill-server && adb start-server")
        print("   - Run: adb connect 127.0.0.1:5555")
        print("   - Check BlueStacks has Android Debug Bridge enabled")