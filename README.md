# Snapp Doctor concept · اسنپ دکتر

What if the front page of [Snapp Doctor](https://snapp.doctor), the Iranian online doctor service, showed the body it takes care of? A glass figure turns slowly with a glowing brain in its head. The view moves down to the heart beating in its chest, then back up. A 10-second loop behind a Persian, right-to-left hero.

**Live:** https://snapp-doctor-concept.vercel.app

<a href="https://snapp-doctor-concept.vercel.app"><img src="public/og-image.jpg" alt="A glass head in profile with a glowing red brain, next to the Persian headline: doctor and psychologist, without queues and waiting" width="100%"></a>

## How it works

React, TypeScript, Tailwind CSS and Vite.

- The head and brain come from an existing video clip. The chest and the heart are new: modelled in code, rendered in Blender, coloured like the glass in the clip and joined to it frame by frame. That code is in `tools/heart-video`.
- White text on a moving video is hard to read, so a blue tint follows the text. Its contrast was measured on 49 screen sizes and 19 moments of the loop.
- With reduced motion switched on, the video stands still on the brain.

## Run it

```bash
npm install
npm run dev
```

## Credits

An unofficial design concept. The Snapp Doctor name and logo belong to their owner. Photos from Pexels, icons from Iconly. The live page uses the Ravi font (licensed, not included in this repo); a clone falls back to a system font.

Design experiment by [Hamzeh](https://hamzeh.framer.ai/?utm_source=snapp-doctor-concept&utm_medium=referral) · Built with Claude.
