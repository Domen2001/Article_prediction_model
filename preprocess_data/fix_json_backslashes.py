import json
import re

def fix_json_file(input_path, output_path):
    """
    Fix JSON file with backslash issues and other formatting problems
    """
    print(f"Reading file: {input_path}")
    
    try:
        with open(input_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        print(f"File loaded successfully. Size: {len(content)} characters")
        
        # Fix backslashes in the content
        fixed_content, stats = fix_backslashes(content)
        
        # Print stats
        print("\n--- Processing Summary ---")
        print(f"Total objects processed: {stats['total']}")
        print(f"Objects with backslashes fixed in title: {stats['title_backslash']}")
        print(f"Objects with backslashes fixed in textversion: {stats['textversion_backslash']}")
        print("-------------------------")
        
        # Validate by parsing as JSON
        try:
            json_data = json.loads(fixed_content)
            print("JSON validation successful!")
            
            # Write the fixed JSON (with proper formatting)
            with open(output_path, 'w', encoding='utf-8') as outfile:
                json.dump(json_data, outfile, ensure_ascii=False, indent=2)
            
            print(f"Fixed JSON saved to: {output_path}")
            
        except json.JSONDecodeError as e:
            print(f"JSON validation failed: {e}")
            print("Saving raw fixed content...")
            
            # Save the raw fixed content even if JSON validation fails
            with open(output_path, 'w', encoding='utf-8') as outfile:
                outfile.write(fixed_content)
            
            print(f"Raw fixed content saved to: {output_path}")
    
    except Exception as e:
        print(f"Error processing file: {e}")

def fix_backslashes(content):
    """
    Fix backslashes and other problematic characters in JSON content
    """
    # Statistics
    stats = {
        "total": 0,
        "title_backslash": 0,
        "textversion_backslash": 0
    }
    
    # Find all instances of "title" and "textversion" fields
    title_pattern = r'"title":"(.*?)",'
    title_matches = list(re.finditer(title_pattern, content))
    
    print(f"Found {len(title_matches)} title fields to check")
    
    for i, match in enumerate(title_matches):
        if i % 100 == 0:
            print(f"Processing title {i+1}/{len(title_matches)}...")
            
        original_text = match.group(1)
        # Replace problematic backslashes
        fixed_text = original_text.replace('\\', '/')
        
        # Only replace if changes were made
        if original_text != fixed_text:
            print(f"Fixing backslash in title: '{original_text[:30]}...' -> '{fixed_text[:30]}...'")
            content = content.replace(f'"title":"{original_text}"', f'"title":"{fixed_text}"')
            stats["title_backslash"] += 1
    
    # Fix backslashes in textversion as well
    textversion_pattern = r'"textversion":"(.*?)",'
    textversion_matches = list(re.finditer(textversion_pattern, content))
    
    print(f"Found {len(textversion_matches)} textversion fields to check")
    
    for i, match in enumerate(textversion_matches):
        if i % 100 == 0:
            print(f"Processing textversion {i+1}/{len(textversion_matches)}...")
            
        original_text = match.group(1)
        # Replace problematic backslashes
        fixed_text = original_text.replace('\\', '/')
        
        # Only replace if changes were made
        if original_text != fixed_text:
            print(f"Fixing backslash in textversion: '{original_text[:30]}...' -> '{fixed_text[:30]}...'")
            content = content.replace(f'"textversion":"{original_text}"', f'"textversion":"{fixed_text}"')
            stats["textversion_backslash"] += 1
    
    # Count total objects as best we can
    object_pattern = r'\{\s*"id":'
    object_matches = re.finditer(object_pattern, content)
    stats["total"] = sum(1 for _ in object_matches)
    
    return content, stats


# if __name__ == "__main__":
#     input_path = r"c:\Users\DomenvanSoest\Prediction_models\data\raw\test_quotation.json"
#     output_path = r"c:\Users\DomenvanSoest\Prediction_models\data\raw\test_quotation_fixed.json"
    
#     fix_json_file(input_path, output_path)

if __name__ == "__main__":
    input_path = r"c:\Users\DomenvanSoest\Prediction_models\data\raw\MSD_all_data_testje.json"
    output_path = r"c:\Users\DomenvanSoest\Prediction_models\data\raw\MSD_all_data_testje.json"
    
    fix_json_file(input_path, output_path)