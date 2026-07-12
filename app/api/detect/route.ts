import { NextResponse } from 'next/server';

export async function POST(request: Request) {
  try {
    const { text, show_explanation } = await request.json();

    if (!text || typeof text !== 'string') {
      return NextResponse.json({ error: 'Text input is required' }, { status: 400 });
    }

    const pythonBackendUrl = process.env.PYTHON_BACKEND_URL;

    // Route A: Using local/remote Python FastAPI backend if configured
    if (pythonBackendUrl) {
      try {
        const response = await fetch(`${pythonBackendUrl.replace(/\/$/, '')}/api/detect`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
          },
          body: JSON.stringify({
            text,
            show_explanation: !!show_explanation,
          }),
        });

        if (!response.ok) {
          const errorText = await response.text();
          throw new Error(`Python API error: ${response.statusText} (${errorText})`);
        }

        const data = await response.json();
        return NextResponse.json(data);
      } catch (err: any) {
        console.error('Failed to query Python backend, falling back to Hugging Face...', err);
        // If they explicitly asked for explanations, and the python backend failed, throw an error
        if (show_explanation) {
          return NextResponse.json(
            { error: `Explanations requested but Python backend failed: ${err.message}` },
            { status: 502 }
          );
        }
      }
    }

    // Route B: Using Hugging Face Serverless Inference API (Fallback)
    if (show_explanation) {
      return NextResponse.json(
        { 
          error: 'Explanations require a Python backend. Please run the local FastAPI server (in the deployment directory) and configure PYTHON_BACKEND_URL in your env variables.' 
        }, 
        { status: 400 }
      );
    }

    const hfToken = process.env.HF_TOKEN;
    if (!hfToken) {
      return NextResponse.json(
        { error: 'Hugging Face API token is not configured on the server' },
        { status: 500 }
      );
    }

    const response = await fetch(
      'https://api-inference.huggingface.co/models/Vignesh-562/imads-ai-detector',
      {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${hfToken}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          inputs: text,
          parameters: {
            wait_for_model: true,
          },
        }),
      }
    );

    if (!response.ok) {
      const errorText = await response.text();
      return NextResponse.json(
        { error: `Hugging Face API error: ${response.statusText} (${errorText})` },
        { status: response.status }
      );
    }

    const data = await response.json();
    return NextResponse.json({ predictions: data });
  } catch (error: any) {
    console.error('Error in detect API:', error);
    return NextResponse.json({ error: error.message || 'Internal Server Error' }, { status: 500 });
  }
}
