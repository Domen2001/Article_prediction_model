import re
import sys

# Get field name from command line argument
if len(sys.argv) > 1:
    field_to_fix = sys.argv[1]
    print(f"Will fix the '{field_to_fix}' field")
else:
    field_to_fix = "textversion"
    print(f"No field specified. Defaulting to '{field_to_fix}'")

input_path = r"c:\Users\DomenvanSoest\Prediction_models\data\raw\MSD_all_data_testje.json"
output_path = r"c:\Users\DomenvanSoest\Prediction_models\data\raw\MSD_all_data_testje.json"

# Read the file content
print("Reading input file...")
with open(input_path, encoding="utf-8") as fin:
    text = fin.read()
print(f"Read {len(text)} characters from file")

def fix_field(json_object, field_name):
    """
    Fix quotation issues in a specified field of a JSON object
    """
    # Find the field in this JSON object
    field_pattern = f'"{field_name}"'
    field_match = re.search(field_pattern, json_object)
    if not field_match:
        # Field not found in this object
        return json_object
    
    field_pos = field_match.start()
    print(f"{field_name} field starts at position {field_pos}")
    
    # Find the beginning of the value (after the colon and whitespace)
    colon_pos = json_object.find(':', field_pos)
    value_start_pos = colon_pos + 1
    # Skip whitespace
    while value_start_pos < len(json_object) and json_object[value_start_pos].isspace():
        value_start_pos += 1
        
    if value_start_pos >= len(json_object) or json_object[value_start_pos] != '"':
        print(f"ERROR: Expected a quote at position {value_start_pos}, found: {json_object[value_start_pos]}")
        return json_object
        
    # This is the position after the opening quote
    content_start_pos = value_start_pos + 1
    
    # Determine next field based on the current field
    next_fields = {
        "title": "date_publication",
        "date_publication": "textversion",
        "textversion": "sentiment",
        "sentiment": "branding",
        "branding": None  # No next field, will look for end of object
    }
    
    next_field = next_fields.get(field_name)
    
    # Find the next field or end of object
    if next_field:
        next_field_pos = json_object.find(f'"{next_field}"', field_pos)
        if next_field_pos == -1:
            # If next field not found, look for end of object
            end_pos = json_object.find('}', field_pos)
        else:
            # Found next field
            end_pos = next_field_pos
    else:
        # No next field defined, look for end of object
        end_pos = json_object.find('}', field_pos)
    
    if end_pos == -1:
        print("ERROR: Could not find end of JSON object")
        return json_object
        
    # Backtrack from next field/end to find the closing quote
    content_end_pos = end_pos - 1
    
    # Skip whitespace and comma
    while content_end_pos > 0 and (json_object[content_end_pos].isspace() or json_object[content_end_pos] == ','):
        content_end_pos -= 1
        
    if content_end_pos <= 0 or json_object[content_end_pos] != '"':
        print(f"ERROR: Expected a quote at position {content_end_pos}, found: {json_object[content_end_pos]}")
        return json_object
        
    # Extract the content
    content = json_object[content_start_pos:content_end_pos]
    quote_count = content.count('"')
    print(f"Found {quote_count} quotes inside content")
    
    # Remove all quotes from the content
    cleaned_content = content.replace('"', '')
    
    # Replace the content with cleaned content
    return json_object[:content_start_pos] + cleaned_content + json_object[content_end_pos:]

try:
    print(f"\nStarting to fix {field_to_fix} fields...")
    
    # Find array boundaries
    array_start = text.find('[')
    array_end = text.rfind(']')
    
    if array_start == -1 or array_end == -1:
        print("WARNING: File doesn't appear to be a JSON array. No [ or ] found.")
        array_start = 0
        array_end = len(text)
    
    # Preserve text before the array
    prefix = text[:array_start+1]  # Include the [
    # Preserve text after the array
    suffix = text[array_end:]      # Include the ]
    
    # Get just the content between [ and ]
    array_content = text[array_start+1:array_end]
    
    # Split the file into individual JSON objects
    object_positions = []
    start_pos = 0
    
    # Find the starting position of each object
    while True:
        # Find the opening brace of the object
        open_brace = array_content.find('{', start_pos)
        if open_brace == -1:
            break
        object_positions.append(open_brace)
        
        # Find the next object delimiter (},)
        next_delimiter = array_content.find('},', open_brace)
        if next_delimiter == -1:
            # Last object in the file
            break
        
        start_pos = next_delimiter + 2  # Move past the delimiter
    
    if not object_positions:
        print("No JSON objects found in the array")
        # Just use the entire content as is
        fixed_text = text
    else:
        print(f"Found {len(object_positions)} JSON objects")
        
        # Process each object separately
        fixed_parts = []
        for i, start_pos in enumerate(object_positions):
            # Determine the end of this object
            if i < len(object_positions) - 1:
                end_pos = object_positions[i+1]
                object_text = array_content[start_pos:end_pos]
            else:
                # Last object
                object_text = array_content[start_pos:]
            
            print(f"\n--- Processing JSON object #{i+1} ---")
            fixed_object = fix_field(object_text, field_to_fix)
            fixed_parts.append(fixed_object)
        
        # Combine the fixed objects with the array structure
        fixed_text = prefix + ''.join(fixed_parts) + suffix
    
    print("\nProcessing completed successfully")
    
    # Write the fixed content to the output file
    with open(output_path, "w", encoding="utf-8") as fout:
        fout.write(fixed_text)
    print(f"Fixed file saved to {output_path}")
    
except Exception as e:
    import traceback
    print(f"ERROR during processing: {e}")
    print(traceback.format_exc())