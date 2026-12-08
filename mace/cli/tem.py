import os

file_path = os.path.abspath(__file__)

parent_directory_path = os.path.dirname(os.path.dirname(os.path.dirname(file_path)))

print(parent_directory_path)
