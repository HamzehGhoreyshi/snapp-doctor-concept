First read ~/Desktop/AI/ai-os/AGENTS.md

# AGENTS.md — snapp-doctor-concept

## First
This project belongs to Hamzeh's AI OS.
Read `~/Desktop/AI/ai-os/AGENTS.md` and follow its session routine.
If you cannot reach that path, ask Hamzeh to also connect the `ai-os` folder.
Project summary lives in: `~/Desktop/AI/ai-os/10_context/projects/snapp-doctor-concept.md`

## This project
- What it is: a one-screen Persian (RTL) hero page for Snapp Doctor (snapp.doctor), with a looping video of a glass body (the view goes from the brain in the head down to the heart in the chest, and back) and liquid-glass UI. Labelled on the page as an unofficial concept.
- Tech stack: Vite, React, TypeScript, Tailwind CSS 4. Ravi font, served from `public/fonts`.
- How to run it: `npm install`, then `npm run dev`. `npm run build` runs the type check and the build.
- How to deploy it: `vercel deploy --prod` from Hamzeh's Mac. Do not connect Vercel to GitHub: the font is not in the repo, so a build from there would lose it. Live: https://snapp-doctor-concept.vercel.app
- Rules specific to this project:
  - Development project: turn on PonyTail at session start (`/ponytail full`) — see `~/Desktop/AI/ai-os/30_skills/ponytail/SKILL.md`.
  - Portfolio link: the published page must show a visible link to `https://hamzeh.framer.ai/?utm_source=snapp-doctor-concept&utm_medium=referral`. Check it is there before every deploy.
  - Ravi is a paid font. Its files stay in `public/fonts` on this Mac and are git-ignored: never commit them. When this site has its FontIran licence code, put it in `src/index.css` and in `public/fonts/FontLicense.txt`.
  - `public/og-image.jpg` is the link preview and the README picture. Take a new one when the look of the page changes.
  - Hero video: `public/hero.mp4` is built by `tools/heart-video/build.sh` (Blender and ffmpeg) from `brain.mp4`, the original clip. The heart belongs in the chest, never in the head. When the view moves, how the chest is framed and how the heart beats are in `scene.py`. Where the body sits on the page is the video's object position in `src/App.tsx`.
  - Text sits on a moving video. After changing the tint, text colours or layout, check contrast on several video frames, including short phones (390×664) and small landscape windows (732×458). Full-size screens alone hide problems.

## Session end (in addition to the AI OS routine)
- Commit and push this project's changes to its own repo.
- Update the project page in ai-os/10_context/projects/snapp-doctor-concept.md directly: state, decisions, next actions.
