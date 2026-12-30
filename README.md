# Watermarks

A web application for generating, embedding, and detecting watermarks. React and FastAPI share one address.

## Run locally

Install uv, Node.js 20 or later, and npm. Run this command from the repository root.

```sh
make run
```

The command installs dependencies, builds the frontend, and starts the server. Open the [web interface](http://127.0.0.1:8000) or the [API documentation](http://127.0.0.1:8000/docs). Use `make run PORT=8080` to change the port. Run `make install` to install dependencies or `make build` to build the frontend into `web/dist`.

Models download on first use and require an internet connection for the initial download. The app runs on the CPU by default. Tree-Ring generation can take several minutes on a CPU. On compatible hardware, run `WATERMARK_DEVICE=mps make run` or `WATERMARK_DEVICE=cuda make run`. The text methods use `Qwen/Qwen3-0.6B` by default. Set `WATERMARK_TEXT_MODEL` to use another model.

## Methods

| Method | Create | Check |
| --- | --- | --- |
| LLM Watermark, Semantic LLM | Generate a continuation from a text prompt | Submit text to see detection metrics |
| AudioSeal | Submit a WAV file and a 16-bit ID | Submit a WAV file to see the decoded ID and metrics |
| StegaStamp | Submit an image and a message of up to 7 UTF-8 bytes | Submit an image to see the extracted message and metrics |
| Grad-CAM JND | Submit an image, a logo, and a key | Submit the image and the same key |
| Grad-CAM JND · PEE | Submit an image and a logo | Submit an image to see the extracted logo |
| Tree-Ring | Generate an image from a prompt | Submit an image to see detection metrics |

AudioSeal returns a mono WAV file at the original sample rate. Image downloads use PNG. For reversible watermarks, check the PNG without converting it. Select **Check result** to open the **Check** tab and verify the result. The tab shows the detection status and metrics immediately. You can also use it to check a different file or text.

Use `GET /api/methods` to list the available methods. Send form fields and files to `POST /api/methods/{id}/{action}`. Supported actions are `embed`, `generate`, and `detect`.
