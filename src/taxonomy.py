import pandas as pd
from pygbif import species
from tqdm import tqdm
import time

def fetch_taxonomy_gbif(species_list):
    """
    Fetches taxonomic hierarchy from GBIF for a list of scientific names.
    
    Args:
        species_list (list): A list of scientific names (strings).
        
    Returns:
        pd.DataFrame: A DataFrame containing the original name and its taxonomy.
    """
    results = []
    
    print(f"Fetching taxonomy for {len(species_list)} species...")
    
    # We use tqdm to show a progress bar, which is helpful for long lists
    for name in tqdm(species_list):
        try:
            # name_backbone searches the GBIF taxonomic backbone
            # strictly looking for species-level matches to avoid fuzzy garbage
            match = species.name_backbone(name=name, rank='species', strict=True)
            
            # Check if a match was actually found
            if match.get('matchType') != 'NONE':
                results.append({
                    'target_species': name,
                    'class': match.get('class', 'Unknown'),
                    'order': match.get('order', 'Unknown'),
                    'family': match.get('family', 'Unknown'),
                    'genus': match.get('genus', 'Unknown'),
                    'gbif_key': match.get('usageKey', None) # Useful for exact mapping later
                })
            else:
                print(f"Warning: No exact match found for '{name}'")
                results.append({
                    'target_species': name,
                    'class': 'Unknown', 'order': 'Unknown', 
                    'family': 'Unknown', 'genus': 'Unknown',
                    'gbif_key': None
                })
                
            # Be polite to the GBIF API to avoid rate limiting
            time.sleep(0.1) 
            
        except Exception as e:
            print(f"Error fetching {name}: {e}")
            
    return pd.DataFrame(results)

# ==========================================
# Example Usage for the Pantanal Dataset
# ==========================================
if __name__ == "__main__":
    # In reality, you would load this list from the competition's train_metadata.csv
    # e.g., train_df = pd.read_csv('train_metadata.csv')
    # pantanal_birds = train_df['scientific_name'].unique().tolist()
    
    pantanal_birds = [
        "Pitangus sulphuratus", # Great Kiskadee
        "Jabiru mycteria",      # Jabiru
        "Cariama cristata",     # Red-legged Seriema
        "Fakeus birdicus"       # Deliberate fake to test the warning
    ]
    
    # Run the fetcher
    taxonomy_df = fetch_taxonomy_gbif(pantanal_birds)
    
    # Save to CSV - this is the file you will upload to Kaggle!
    output_filename = "pantanal_taxonomy_features.csv"
    taxonomy_df.to_csv(output_filename, index=False)
    
    print(f"\nSuccess! Saved taxonomy data to {output_filename}")
    print(taxonomy_df.head())



# Once you upload pantanal_taxonomy_features.csv to Kaggle, you can merge it with the competition's training data. 
# This allows you to encode the taxonomy labels (e.g., using LabelEncoder) and feed them into a multi-head neural network,
# where your model predicts the Family, Genus, and Species simultaneously. This forces the model to learn hierarchical 
# acoustic features, which heavily penalizes ridiculous misclassifications!

# Would you like me to show you how to structure a PyTorch Dataset and nn.Module to accept these hierarchical taxonomic 
# labels?