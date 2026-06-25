import numpy as np
import os
from PIL import Image
import glob


DATASET_PATH = "yalefaces" 


def load_and_standardize(filepath):
    """
    Reads image, converts to vector, and applies Z-Score Standardization.
    Formula: (x - mean) / std
    """
    try:
        with Image.open(filepath) as img:
            img = img.convert('L') # Grayscale
            img = img.resize((160, 121)) 
            arr = np.array(img, dtype=np.float64)
            vec = arr.flatten()
            
            mean = np.mean(vec)
            std = np.std(vec)
            if std == 0: std = 1e-8 
            
            vec = (vec - mean) / std
            return vec
            
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
        return None

def train_pca_model(training_data, variance_threshold=0.99):
    """
    Computes PCA basis and mean for the training matrix.
    training_data: (Features x Samples)
    """
    mean_vec = np.mean(training_data, axis=1, keepdims=True)
    
    centered_data = training_data - mean_vec
    
   
    C_small = np.dot(centered_data.T, centered_data)
    
    eigenvalues, eigenvectors_small = np.linalg.eigh(C_small)
    
    sorted_idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[sorted_idx]
    eigenvectors_small = eigenvectors_small[:, sorted_idx]
    
    basis = np.dot(centered_data, eigenvectors_small)
    
    for i in range(basis.shape[1]):
        n = np.linalg.norm(basis[:, i])
        if n > 1e-15:
            basis[:, i] /= n
            
    total_var = np.sum(eigenvalues)
    if total_var == 0: total_var = 1
    
    cumulative_var = np.cumsum(eigenvalues) / total_var
    k = np.searchsorted(cumulative_var, variance_threshold) + 1
    
    k = min(k, training_data.shape[1])
    
    return basis[:, :k], mean_vec

def get_reconstruction_loss(basis, mean_vec, test_vec):
    """
    Projects test image into PCA space and measures how well it fits.
    """
    centered = test_vec.reshape(-1, 1) - mean_vec
    
    weights = np.dot(basis.T, centered)
    
    reconstructed = np.dot(basis, weights) + mean_vec
    
    loss = np.linalg.norm(test_vec.reshape(-1, 1) - reconstructed)
    return loss


def run_task_1_person_id():
    print("\n" + "="*40)
    print("TASK 1: PERSON IDENTIFICATION")
    print("="*40)
    
    subjects = [f"subject{i:02d}" for i in range(1, 16)]
    models = {}
    test_set = []
    
    print("Training 15 Subject Models...")
    
    for subj in subjects:
        pattern = os.path.join(DATASET_PATH, f"{subj}.*")
        files = glob.glob(pattern)
        
        valid_files = [f for f in files if "txt" not in f and os.path.getsize(f) > 0]
        
        if len(valid_files) < 11:
            print(f"Skipping {subj}: Found {len(valid_files)} images")
            continue
            
        np.random.seed(10) 
        np.random.shuffle(valid_files)
        
        train_files = valid_files[:10]
        test_file = valid_files[10]
        
        vectors = [load_and_standardize(f) for f in train_files]
        vectors = [v for v in vectors if v is not None]
        
        if not vectors: continue
        
        X = np.column_stack(vectors)
        basis, mean = train_pca_model(X)
        
        models[subj] = (basis, mean)
        
        t_vec = load_and_standardize(test_file)
        if t_vec is not None:
            test_set.append((subj, t_vec))

    print(f"Testing on {len(test_set)} images...")
    correct = 0
    
    for true_id, vec in test_set:
        min_loss = float('inf')
        predicted_id = None
        
        for model_id, (basis, mean) in models.items():
            loss = get_reconstruction_loss(basis, mean, vec)
            if loss < min_loss:
                min_loss = loss
                predicted_id = model_id
        
        if predicted_id == true_id:
            correct += 1
            print(f"Test {true_id}: CORRECT | Loss: {min_loss:.2f}")
        else:
            print(f"Test {true_id}: WRONG (Got {predicted_id}) | Loss: {min_loss:.2f}")

    if len(test_set) > 0:
        acc = (correct / len(test_set)) * 100
        print(f"\nTask 1 Accuracy: {acc:.2f}%")


def run_task_2_expression():
    print("\n" + "="*40)
    print("TASK 2: EXPRESSION RECOGNITION")
    print("="*40)
    
    expressions = ['happy', 'normal', 'sad', 'sleepy', 'surprised', 'wink']
    all_subjects = [f"subject{i:02d}" for i in range(1, 16)]
    
    train_subjs = all_subjects[:10]
    test_subjs = all_subjects[10:]
    
    models = {}
    
    print("Training 6 Expression Models...")
    
    for expr in expressions:
        train_vecs = []
        for subj in train_subjs:
            pattern = os.path.join(DATASET_PATH, f"{subj}.*{expr}*")
            files = glob.glob(pattern)
            
            if files:
                v = load_and_standardize(files[0])
                if v is not None: train_vecs.append(v)
        
        if len(train_vecs) > 0:
            X = np.column_stack(train_vecs)
            basis, mean = train_pca_model(X)
            models[expr] = (basis, mean)
        else:
            print(f"Warning: No data for expression '{expr}'")

    print(f"Testing on unseen subjects (Subjects 11-15)...")
    correct = 0
    total = 0
    
    for subj in test_subjs:
        for true_expr in expressions:
            pattern = os.path.join(DATASET_PATH, f"{subj}.*{true_expr}*")
            files = glob.glob(pattern)
            
            if not files: continue
            
            vec = load_and_standardize(files[0])
            if vec is None: continue
            
            total += 1
            min_loss = float('inf')
            predicted_expr = None
            
            for model_expr, (basis, mean) in models.items():
                loss = get_reconstruction_loss(basis, mean, vec)
                if loss < min_loss:
                    min_loss = loss
                    predicted_expr = model_expr
            
            if predicted_expr == true_expr:
                correct += 1
            
            

    if total > 0:
        acc = (correct / total) * 100
        print(f"Task 2 Accuracy: {acc:.2f}% ({correct}/{total} correct)")
    else:
        print("No test data found for Task 2.")


if __name__ == "__main__":
    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: Dataset folder '{DATASET_PATH}' not found.")
    else:
        run_task_1_person_id()
        run_task_2_expression()