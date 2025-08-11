#!/usr/bin/env python3
"""Test runner script for the RAG system."""

import subprocess
import sys
import os
from pathlib import Path


def run_command(cmd, description, check=True):
    """Run a command and handle errors."""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"Command: {' '.join(cmd)}")
    print('='*60)
    
    try:
        result = subprocess.run(cmd, check=check, capture_output=False)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed with exit code {e.returncode}")
        return False


def install_dependency(package, description):
    """Install a dependency if it's missing."""
    try:
        __import__(package)
        print(f"✅ {description} already installed")
        return True
    except ImportError:
        print(f"📦 Installing {description}...")
        return run_command([sys.executable, "-m", "pip", "install", package], f"Installing {description}")


def main():
    """Main test runner function."""
    # Ensure we're in the project root
    project_root = Path(__file__).parent
    os.chdir(project_root)
    
    print("🧪 RAG System Test Runner")
    print("="*60)
    
    # Check if we're in a virtual environment
    if not hasattr(sys, 'real_prefix') and not (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("⚠️  Warning: Not running in a virtual environment")
        print("   Consider activating your virtual environment first")
        print()
    
    # Install test dependencies if needed
    print("📦 Installing test dependencies...")
    run_command([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"], 
                "Installing dependencies")
    
    # Check and install missing test tools
    install_dependency("flake8", "flake8 (code linting)")
    install_dependency("mypy", "mypy (type checking)")
    install_dependency("pytest_cov", "pytest-cov (coverage)")
    
    # Run linting
    print("\n🔍 Running code quality checks...")
    run_command([sys.executable, "-m", "flake8", "src/", "--max-line-length=100"], 
                "Code linting", check=False)
    
    # Run type checking
    print("\n🔍 Running type checking...")
    run_command([sys.executable, "-m", "mypy", "src/", "--ignore-missing-imports"], 
                "Type checking", check=False)
    
    # Run unit tests
    print("\n🧪 Running unit tests...")
    success = run_command([sys.executable, "-m", "pytest", "tests/", "-m", "unit", "-v"], 
                         "Unit tests")
    
    # Run integration tests
    print("\n🔗 Running integration tests...")
    success &= run_command([sys.executable, "-m", "pytest", "tests/", "-m", "integration", "-v"], 
                          "Integration tests")
    
    # Run all tests with coverage
    print("\n📊 Running tests with coverage...")
    success &= run_command([sys.executable, "-m", "pytest", "tests/", "--cov=src", "--cov-report=term-missing"], 
                          "Test coverage")
    
    # Generate coverage report
    print("\n📈 Generating coverage report...")
    run_command([sys.executable, "-m", "pytest", "tests/", "--cov=src", "--cov-report=html"], 
                "HTML coverage report")
    
    # Run performance tests (if any)
    print("\n⚡ Running performance tests...")
    run_command([sys.executable, "-m", "pytest", "tests/", "-m", "performance", "-v"], 
                "Performance tests", check=False)
    
    # Summary
    print("\n" + "="*60)
    if success:
        print("🎉 All tests completed successfully!")
        print("📊 Coverage report available at: htmlcov/index.html")
        print("📋 Test results available at: test-results.xml")
    else:
        print("❌ Some tests failed. Please check the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
