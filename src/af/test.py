import asyncio

import httpx


async def main():
    client = httpx.AsyncClient(base_url="https://api.deepseek.com/anthropic")
    async with client.stream(
        "POST",
        "/v1/messages",
        json={
            "model": "deepseek-flash",
            "output_config": {"effort": "low"},
            "system": [
                {"type": "text", "text": "你是一名只能助手。"},
            ],
            "messages": [
                {
                    "role": "user1",
                    "content": [
                        # {
                        #     "type": "image",
                        #     "source": {
                        #         "type": "url",
                        #         "url": "https://tse3.mm.bing.net/th/id/OIP.pea6D-hnSL3yv83SJChulAHaE7?r=0&rs=1&pid=ImgDetMain&o=7&rm=3",
                        #     },
                        # },
                        {"type": "text", "text": "说一个程序员笑话。"},
                    ],
                },
            ],
            "tools": [
                {
                    "name": "write_file",
                    "description": (
                        "Writes the specified content to a file. "
                        "Creates the file if it does not exist, or overwrites the existing content if it already exists. "
                        "Suitable for creating new files or fully replacing file contents."
                    ),
                    "input_schema": {
                        "type": "object",
                        "properties": {
                            "file": {
                                "type": "string",
                                "description": "Path to the target file, which can be a relative or absolute path.",
                            },
                            "content": {
                                "type": "string",
                                "description": "The full text content to be written to the file.",
                            },
                        },
                        "required": ["file", "content"],
                    },
                }
            ],
            "stream": True,
        },
        headers={
            "x-api-key": "sk-75b6659d5727478bb2038a50287ba452",
        },
    ) as response:
        # response.is_error
        print(response.status_code)
        await response.aread()
        print(response.text)
        async for chunk in response.aiter_lines():
            if not chunk.startswith("data:"):
                continue
            data = chunk[5:].strip()
            print(data)


asyncio.run(main())
