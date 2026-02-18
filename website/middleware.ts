import { NextRequest, NextResponse } from "next/server";

const SITE_PASSWORD = process.env.SITE_PASSWORD || "Boundless";

export function middleware(request: NextRequest) {
  const authCookie = request.cookies.get("site-auth");

  if (authCookie?.value === SITE_PASSWORD) {
    return NextResponse.next();
  }

  // Check if this is a password submission
  if (request.method === "POST") {
    return handleLogin(request);
  }

  // Show login page
  return new NextResponse(loginPage(), {
    status: 401,
    headers: { "Content-Type": "text/html" },
  });
}

async function handleLogin(request: NextRequest) {
  const formData = await request.formData();
  const password = formData.get("password") as string;

  if (password === SITE_PASSWORD) {
    const response = NextResponse.redirect(request.url, 302);
    response.cookies.set("site-auth", password, {
      httpOnly: true,
      secure: true,
      sameSite: "lax",
      maxAge: 60 * 60 * 24 * 7, // 1 week
    });
    return response;
  }

  return new NextResponse(loginPage("Incorrect password"), {
    status: 401,
    headers: { "Content-Type": "text/html" },
  });
}

function loginPage(error?: string) {
  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Verifiable News</title>
  <style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    body {
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      background: #09090b;
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      color: #fafafa;
    }
    .container {
      width: 100%;
      max-width: 380px;
      padding: 2rem;
    }
    h1 {
      font-size: 1.25rem;
      font-weight: 600;
      margin-bottom: 0.25rem;
      text-align: center;
    }
    .subtitle {
      font-size: 0.875rem;
      color: #71717a;
      text-align: center;
      margin-bottom: 2rem;
    }
    form { display: flex; flex-direction: column; gap: 0.75rem; }
    input {
      width: 100%;
      padding: 0.625rem 0.875rem;
      background: #18181b;
      border: 1px solid #27272a;
      border-radius: 0.5rem;
      color: #fafafa;
      font-size: 0.875rem;
      outline: none;
      transition: border-color 0.15s;
    }
    input:focus { border-color: #3f3f46; }
    button {
      width: 100%;
      padding: 0.625rem;
      background: #fafafa;
      color: #09090b;
      border: none;
      border-radius: 0.5rem;
      font-size: 0.875rem;
      font-weight: 500;
      cursor: pointer;
      transition: background 0.15s;
    }
    button:hover { background: #d4d4d8; }
    .error {
      font-size: 0.8125rem;
      color: #ef4444;
      text-align: center;
    }
  </style>
</head>
<body>
  <div class="container">
    <h1>Verifiable News</h1>
    <p class="subtitle">Enter password to continue</p>
    ${error ? `<p class="error">${error}</p>` : ""}
    <form method="POST">
      <input type="password" name="password" placeholder="Password" autofocus required />
      <button type="submit">Enter</button>
    </form>
  </div>
</body>
</html>`;
}

export const config = {
  matcher: ["/((?!_next/static|_next/image|favicon.ico).*)"],
};
