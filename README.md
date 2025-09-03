from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import cv2

# Carrega os vetores e caminhos pré-calculados
with open('embeddings.pkl', 'rb') as f:
    feature_list = pickle.load(f)

with open('paths.pkl', 'rb') as f:
    image_paths = pickle.load(f)

def recommend_similar_images(query_image_path, model, feature_list, image_paths, top_n=5):
    """
    Encontra e exibe as imagens mais similares a uma imagem de busca.
    """
    # 1. Extrai as características da imagem de busca
    query_features = extract_features(query_image_path, model)
    
    # 2. Calcula a similaridade de cossenos com todas as imagens do catálogo
    similarities = cosine_similarity([query_features], feature_list)[0]
    
    # 3. Obtém os índices das imagens mais similares
    # Argsort ordena os índices do menor para o maior, então pegamos os últimos N
    top_indices = np.argsort(similarities)[-top_n-1:-1][::-1]
    
    # --- Visualização dos resultados ---
    plt.figure(figsize=(15, 10))
    
    # Imagem de busca
    plt.subplot(1, top_n + 1, 1)
    query_img = cv2.imread(query_image_path)
    plt.imshow(cv2.cvtColor(query_img, cv2.COLOR_BGR2RGB))
    plt.title("Imagem de Busca")
    plt.axis('off')
    
    # Imagens recomendadas
    for i, idx in enumerate(top_indices):
        recommended_img_path = image_paths[idx]
        recommended_img = cv2.imread(recommended_img_path)
        
        plt.subplot(1, top_n + 1, i + 2)
        plt.imshow(cv2.cvtColor(recommended_img, cv2.COLOR_BGR2RGB))
        plt.title(f"Rec. {i+1}\nSim: {similarities[idx]:.2f}")
        plt.axis('off')
        
    plt.tight_layout()
    plt.show()

# --- TESTE DO SISTEMA ---
# Escolha uma imagem do seu dataset para testar
query_image = 'dataset/sapato/sapato_005.jpg'
recommend_similar_images(query_image, model, feature_list, image_paths, top_n=5)
