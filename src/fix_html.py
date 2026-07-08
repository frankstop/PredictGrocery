def fix_html_paths(html_path):
    print(f"Fixing image paths in {html_path}...")
    with open(html_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Replace the relative path to work within the docs directory
    modified_content = content.replace("../reports/plots/", "reports/plots/")
    
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(modified_content)
    print("Paths fixed successfully.")

if __name__ == "__main__":
    fix_html_paths("docs/index.html")
