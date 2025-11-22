import os

root = r"C:\Users\Rup\Downloads\Apple2021\Apple2021\data"

for dirpath, dirnames, filenames in os.walk(root):
    print("\nDirectory:", dirpath)
    for f in filenames:
        print("   ", f)
