import pandas as pd
import numpy as np
import os

def generate_synthetic_data(num_samples=1000):
    np.random.seed(42)
    
    data = {
        'keyword_match_score': np.random.uniform(0.1, 1.0, num_samples),
        'num_action_verbs': np.random.randint(5, 50, num_samples),
        'readability_score': np.random.uniform(30.0, 95.0, num_samples),  # Flesch reading ease
        'has_education': np.random.choice([0, 1], num_samples, p=[0.05, 0.95]),
        'has_skills': np.random.choice([0, 1], num_samples, p=[0.1, 0.9]),
        'has_experience': np.random.choice([0, 1], num_samples, p=[0.2, 0.8]),
        'resume_length': np.random.randint(200, 1500, num_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Calculate an underlying "true" ATS score with some noise
    # Weightings: 
    # Keyword Match 40%
    # Action Verbs 15% (cap at 30 verbs)
    # Readability 10%
    # Sections Presence 25% (Edu 5%, Skills 5%, Exp 15%)
    # Length Penalty 10% (ideal between 400 and 800)
    
    def calculate_score(row):
        score = 0
        
        # Keyword Match (Max 40)
        score += row['keyword_match_score'] * 40
        
        # Action Verbs (Max 15)
        verbs = min(row['num_action_verbs'], 30)
        score += (verbs / 30) * 15
        
        # Readability (Max 10) - Ideal is around 60-70
        readability = row['readability_score']
        if 50 <= readability <= 80:
            score += 10
        elif readability < 50:
            score += 10 * (readability / 50)
        else:
            score += 10 * ((100 - readability) / 20)
            
        # Sections (Max 25)
        score += row['has_education'] * 5
        score += row['has_skills'] * 5
        score += row['has_experience'] * 15
        
        # Length (Max 10)
        length = row['resume_length']
        if 400 <= length <= 800:
            score += 10
        elif length < 400:
            score += 10 * (length / 400)
        else:
            score += max(0, 10 - ((length - 800) / 70))
            
        # Add random noise +/- 5
        score += np.random.normal(0, 3)
        return min(max(int(score), 0), 100)
        
    df['ats_score'] = df.apply(calculate_score, axis=1)
    
    # Classification logic
    def classify(score):
        if score < 50:
            return 'Weak'
        elif score < 75:
            return 'Average'
        else:
            return 'Strong'
            
    df['classification'] = df['ats_score'].apply(classify)
    
    # Save the dataset
    os.makedirs('../data', exist_ok=True)
    df.to_csv('../data/resume_data.csv', index=False)
    print("Synthetic data generated at data/resume_data.csv")

if __name__ == "__main__":
    generate_synthetic_data()
