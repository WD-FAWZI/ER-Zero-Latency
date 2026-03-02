import os
import shutil

os.makedirs('presentation', exist_ok=True)
os.makedirs('assets', exist_ok=True)

try:
    shutil.move('architecture_visualizer.html', 'presentation/architecture_visualizer.html')
except Exception as e:
    print(e)
    
try:
    shutil.move('finale.html', 'presentation/finale.html')
except Exception as e:
    print(e)

try:
    shutil.move('logo.png', 'assets/logo.png')
except Exception as e:
    print(e)

print("Done moving files.")
