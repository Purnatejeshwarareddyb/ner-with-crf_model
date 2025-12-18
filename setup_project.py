"""
Setup script to create all necessary directories and __init__.py files
Run this once to set up the project structure
"""
import os


def create_project_structure():
    """Create all necessary directories and files"""

    print("🚀 Setting up Legal NER Project Structure...")
    print("=" * 60)

    # Directories to create
    directories = [
        'models',
        'utils',
        'data',
        'outputs'
    ]

    # Create directories
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}/")

        # Create __init__.py for Python packages
        if directory in ['models', 'utils']:
            init_file = os.path.join(directory, '__init__.py')
            with open(init_file, 'w') as f:
                f.write(f'"""\n{directory.capitalize()} package for Legal NER\n"""\n')
            print(f"  ✓ Created: {init_file}")

    print("\n" + "=" * 60)
    print("✅ Project structure created successfully!")
    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Run the application: python main.py")
    print("=" * 60)


if __name__ == "__main__":
    create_project_structure()