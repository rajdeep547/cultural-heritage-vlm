import json
import os
from PIL import Image, ImageDraw
import math
from pathlib import Path

class CulturalHeritageDataset:
    """Prepare cultural heritage dataset in LLaVA format"""
    
    def __init__(self, data_dir="./data", output_dir="./data/processed"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def create_sample_images(self):
        """Create sample images for testing"""
        images_dir = self.data_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        
        # Create sample images
        sample_artifacts = [
            {"name": "bronze_crown", "color": "#D4A574", "title": "Silla Gold Crown"},
            {"name": "celadon_vase", "color": "#98B89A", "title": "Goryeo Celadon Vase"},
            {"name": "buddha_statue", "color": "#C4956A", "title": "Buddhist Statue"},
            {"name": "jade_ornament", "color": "#6B8E6B", "title": "Jade Ornament"},
            {"name": "porcelain_bowl", "color": "#F5F5DC", "title": "White Porcelain Bowl"},
        ]
        
        for i, artifact in enumerate(sample_artifacts, 1):
            # Create image
            img = Image.new('RGB', (512, 512), color=artifact["color"])
            draw = ImageDraw.Draw(img)
            
            # Draw artifact shape (circle with decorations)
            draw.ellipse([100, 100, 412, 412], outline='#2C1810', width=8)
            
            # Add decorative elements
            for j in range(8):
                angle = j * 45
                x = 256 + 150 * math.cos(math.radians(angle))
                y = 256 + 150 * math.sin(math.radians(angle))
                draw.ellipse([x-15, y-15, x+15, y+15], fill='#2C1810', outline='#2C1810', width=2)
            
            # Add center decoration
            draw.ellipse([180, 180, 332, 332], outline='#2C1810', width=5)
            
            # Save image
            img_path = images_dir / f"artifact_{i:03d}.jpg"
            img.save(img_path)
            print(f"Created: {img_path}")
            
    def create_sample_data(self):
        """Create sample museum-grade annotations"""
        
        # Create sample images first
        self.create_sample_images()
        
        sample_data = [
            {
                "id": "artifact_001",
                "image": "artifact_001.jpg",
                "title": "Silla Gold Crown",
                "period": "5th-6th Century",
                "technique": "Forged gold with jade ornaments",
                "culture": "Silla Kingdom",
                "descriptions": {
                    "en": "A magnificent gold crown from the Silla Kingdom, featuring intricate tree-like branches adorned with comma-shaped jade ornaments. The crown's openwork design displays exceptional metalworking skill, with delicate gold filigree patterns framing the central structure. The jade pieces, suspended from the branches, suggest both aesthetic beauty and ceremonial significance in ancient Korean royalty.",
                    "ko": "신라시대의 웅장한 금관으로, 나뭇가지 모양의 세부 장식과 반달 모양의 옥장식으로 장식되어 있습니다. 개방형 공예 디자인은 뛰어난 금속 가공 기술을 보여주며, 중앙 구조를 감싸는 섬세한 금 세공 문양이 특징입니다."
                }
            },
            {
                "id": "artifact_002",
                "image": "artifact_002.jpg",
                "title": "Goryeo Celadon Vase",
                "period": "12th Century",
                "technique": "Jade-green celadon with inlaid design",
                "culture": "Goryeo Dynasty",
                "descriptions": {
                    "en": "An exquisite Goryeo celadon vase displaying the characteristic jade-green glaze that defines this period's ceramic mastery. The vase features intricate inlaid designs depicting cranes and clouds, representing longevity and transcendence in Korean art.",
                    "ko": "고려시대의 절묘한 청자병으로, 이 시기 도자기 예술을 대표하는 비취색 유약이 특징입니다. 학과 구름을 묘사한 정교한 상감 디자인은 한국 미술에서 장수와 초월을 상징합니다."
                }
            },
            {
                "id": "artifact_003",
                "image": "artifact_003.jpg",
                "title": "Buddhist Statue",
                "period": "8th Century",
                "technique": "Bronze casting",
                "culture": "Unified Silla",
                "descriptions": {
                    "en": "A serene bronze Buddha statue from the Unified Silla period, embodying the refined aesthetic of East Asian Buddhist art. The statue features elongated earlobes, a gentle smile, and hands in the meditation mudra.",
                    "ko": "통일신라시대의 평화로운 청동 불상으로, 동아시아 불교 예술의 세련된 미학을 구현하고 있습니다. 긴 귓불, 온화한 미소, 선정인의 손 모양이 특징입니다."
                }
            }
        ]
        
        # Create LLaVA format
        llava_data = []
        
        for item in sample_data:
            # English conversation
            llava_data.append({
                "id": f"{item['id']}_en",
                "image": item["image"],
                "conversations": [
                    {
                        "from": "human",
                        "value": f"Describe this cultural heritage artifact in museum-quality English. This is a {item['title']} from the {item['period']}."
                    },
                    {
                        "from": "gpt",
                        "value": item["descriptions"]["en"]
                    }
                ]
            })
            
            # Korean conversation
            llava_data.append({
                "id": f"{item['id']}_ko",
                "image": item["image"],
                "conversations": [
                    {
                        "from": "human",
                        "value": f"이 문화유산을 한국어로 박물관 수준으로 설명해주세요. 이 작품은 {item['period']}의 {item['title']}입니다."
                    },
                    {
                        "from": "gpt",
                        "value": item["descriptions"]["ko"]
                    }
                ]
            })
        
        # Save dataset
        output_file = self.output_dir / "cultural_heritage.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(llava_data, f, ensure_ascii=False, indent=2)
            
        print(f"✅ Created {len(llava_data)} samples in {output_file}")
        
        # Create test data
        test_file = self.output_dir / "test_data.json"
        with open(test_file, "w", encoding="utf-8") as f:
            json.dump(llava_data[:2], f, ensure_ascii=False, indent=2)
            
        print(f"✅ Created test data in {test_file}")
        
        return llava_data

if __name__ == "__main__":
    # Create dataset
    dataset = CulturalHeritageDataset()
    dataset.create_sample_data()
    
    print("\n📝 Dataset created successfully!")
    print("   - Images in: data/images/")
    print("   - Annotations in: data/processed/")
    print("\n📂 Next steps:")
    print("   1. Add more images to data/images/")
    print("   2. Update annotations in data/processed/cultural_heritage.json")
    print("   3. Run training: python src/train.py --config configs/training_config.yaml")