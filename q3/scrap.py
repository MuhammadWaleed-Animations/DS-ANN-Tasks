import os
import magic
import mimetypes
from icrawler.builtin import BingImageCrawler


def fix_extensions(save_dir):
    for fname in os.listdir(save_dir):
        fpath = os.path.join(save_dir, fname)
        if not os.path.isfile(fpath):
            continue
        mime = magic.from_file(fpath, mime=True)
        ext = mimetypes.guess_extension(mime)
        if ext is None:
            continue
        # mimetypes sometimes returns .jpe for jpeg
        if ext == ".jpe":
            ext = ".jpg"
        current_ext = os.path.splitext(fname)[1].lower()
        if current_ext != ext:
            new_path = os.path.splitext(fpath)[0] + ext
            os.rename(fpath, new_path)


def download_images(query, num_images=10, save_dir="dataset"):
    os.makedirs(save_dir, exist_ok=True)

    # Use query variations to get more results when Bing runs out
    variations = [
        query,
        query + " HD",
        query + " wallpaper",
        query + " photo",
    ]

    for variation in variations:
        current = len(os.listdir(save_dir))
        if current >= num_images:
            break
        remaining = num_images - current
        print(f"[INFO] Searching: '{variation}' (have {current}/{num_images})...")
        crawler = BingImageCrawler(storage={"root_dir": save_dir})
        crawler.crawl(keyword=variation, max_num=remaining)
        fix_extensions(save_dir)

    total = len(os.listdir(save_dir))
    print(f"\nDone. {total} images saved to '{save_dir}/'.")


if __name__ == "__main__":
    query = input("Enter search query: ")
    num = int(input("Enter number of images: "))
    save_dir = input("Enter dataset folder name: ")
    download_images(query, num, save_dir)
