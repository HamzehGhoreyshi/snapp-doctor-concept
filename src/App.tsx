import { useRef, useState, type ReactNode } from 'react';
import { CloseIcon, MenuIcon, UserCircleIcon } from './icons';

const LINKS = [
  { label: 'خانه', href: '#' },
  { label: 'مشاوره پزشکی', href: 'https://snapp.doctor/consultation/' },
  { label: 'مشاوره روانشناسی', href: 'https://snapp.doctor/psychology/' },
];

const AVATARS = [774909, 1222271, 1239291, 697509].map(
  (id) => `https://images.pexels.com/photos/${id}/pexels-photo-${id}.jpeg?auto=compress&cs=tinysrgb&w=100`,
);

// Nine dots in rows of 1, 3 and 5, on a 4.375px pitch that fills the 20px box.
const TRIANGLE = [0, 1, 2].flatMap((row) =>
  Array.from({ length: row * 2 + 1 }, (_, i) => ({ left: (2 - row + i) * 4.375, top: (row + 1) * 4.375 })),
);

const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

function Stat({ icon, value, label }: { icon: ReactNode; value: string; label: string }) {
  return (
    <div>
      {icon}
      <p className="mt-3 text-xl text-white sm:text-2xl md:text-3xl">{value}</p>
      <p className="mt-1 text-xs font-light text-white/80 sm:text-sm">{label}</p>
    </div>
  );
}

export default function App() {
  const [menuOpen, setMenuOpen] = useState(false);
  const menuButton = useRef<HTMLButtonElement>(null);

  return (
    <div
      className="relative flex min-h-dvh flex-col overflow-hidden bg-navy font-sans antialiased"
      onKeyDown={(e) => {
        if (e.key !== 'Escape' || !menuOpen) return;
        setMenuOpen(false);
        menuButton.current?.focus();
      }}
    >
      {/* The position keeps the head centred on phones and left of the text on wide screens. */}
      <video
        className="absolute inset-0 size-full object-cover object-[42%] landscape:object-[78%]"
        src="/hero.mp4"
        autoPlay={!reducedMotion}
        loop
        muted
        playsInline
        aria-hidden="true"
      />
      <div className="tint absolute inset-0" />

      <header className="relative z-20 flex items-center justify-between px-5 pt-6 sm:px-8 sm:pt-8 md:px-16 lg:px-20">
        <img src="/logo.svg" alt="اسنپ دکتر" className="h-8 brightness-0 invert md:h-9" />

        <nav aria-label="منوی اصلی" className="liquid-glass hidden gap-8 rounded-full px-8 py-3 md:flex">
          {LINKS.map(({ label, href }, i) => (
            <a
              key={label}
              href={href}
              aria-current={i === 0 ? 'page' : undefined}
              className={`text-sm font-medium transition-colors hover:text-white ${i === 0 ? 'text-white' : 'text-white/85'}`}
            >
              {label}
            </a>
          ))}
        </nav>

        <div className="liquid-glass hidden size-10 place-items-center rounded-full md:grid">
          <UserCircleIcon className="size-5 text-white/80" />
        </div>

        <button
          ref={menuButton}
          type="button"
          aria-label={menuOpen ? 'بستن منو' : 'باز کردن منو'}
          aria-expanded={menuOpen}
          aria-controls="mobile-menu"
          onClick={() => setMenuOpen(!menuOpen)}
          className="liquid-glass z-50 grid size-10 place-items-center rounded-full text-white md:hidden"
        >
          <MenuIcon className={`absolute size-5 transition-all duration-300 ${menuOpen ? 'rotate-90 scale-0 opacity-0' : ''}`} />
          <CloseIcon className={`absolute size-5 transition-all duration-300 ${menuOpen ? '' : 'rotate-90 scale-0 opacity-0'}`} />
        </button>
      </header>

      {/* `invisible` also takes the hidden side out of the tab order. */}
      <div
        id="mobile-menu"
        className={`fixed inset-0 z-10 flex items-center justify-center bg-black/80 backdrop-blur-xl transition-[opacity,visibility] duration-500 ease-out md:hidden ${menuOpen ? '' : 'invisible opacity-0'}`}
      >
        <nav
          aria-label="منوی موبایل"
          className={`flex flex-col items-center gap-8 transition-transform duration-500 ease-out ${menuOpen ? '' : '-translate-y-8'}`}
        >
          {LINKS.map(({ label, href }) => (
            <a key={label} href={href} onClick={() => setMenuOpen(false)} className="text-2xl font-medium text-white">
              {label}
            </a>
          ))}
          <div className="flex items-center gap-3">
            <div className="liquid-glass grid size-10 place-items-center rounded-full">
              <UserCircleIcon className="size-5 text-white/80" />
            </div>
            <span className="text-sm font-light text-white/60">حساب من</span>
          </div>
        </nav>
      </div>

      <main
        className={`relative z-10 flex flex-1 flex-col justify-between gap-12 px-5 pb-8 transition-[opacity,visibility] duration-500 ease-out sm:px-8 md:px-16 md:pb-12 lg:px-20 ${menuOpen ? 'max-md:invisible max-md:opacity-0' : ''}`}
      >
        <div className="mt-14 max-w-2xl sm:mt-20 md:mt-28">
          <div className="liquid-glass mb-5 inline-flex items-center gap-2.5 rounded-full px-3 py-1.5 sm:mb-6 sm:gap-3 sm:px-4 sm:py-2">
            <div className="flex -space-x-2">
              {AVATARS.map((src) => (
                <img key={src} src={src} alt="" className="size-5 rounded-full border-2 border-white/20 object-cover sm:size-6" />
              ))}
            </div>
            <span className="text-xs font-light text-white/90 sm:text-sm">کنار شما در مسیر سلامتی</span>
          </div>

          {/* Persian letters join, so no negative tracking; their dots and tails need a taller line. */}
          <h1 className="text-[min(2.25rem,11vw)] leading-[1.3] text-white sm:text-5xl xl:text-6xl 2xl:text-7xl">
            پزشک و روانشناس
            <br />
            بدون صف و انتظار
          </h1>
          <p className="mt-4 text-sm font-light text-white/90 sm:mt-5 sm:text-base md:text-lg">متنی یا تلفنی. سریع و محرمانه.</p>
          <a
            href="https://snapp.doctor/consultation/"
            className="liquid-glass mt-6 inline-block rounded-full px-6 py-3 text-sm font-medium text-white transition duration-300 hover:bg-white/10 sm:mt-8 sm:px-7 sm:py-3.5"
          >
            شروع مشاوره
          </a>
        </div>

        <div className="flex flex-wrap items-end justify-between gap-6">
          <div className="flex items-end gap-6 sm:gap-10 md:gap-16">
            <Stat
              icon={
                <div className="relative size-5">
                  {TRIANGLE.map((dot, i) => (
                    <span key={i} className="absolute size-[2.5px] bg-white/60" style={dot} />
                  ))}
                </div>
              }
              value="۲۴ ساعته"
              label="در هر زمان و مکان"
            />
            <Stat
              icon={
                <div className="grid w-fit grid-cols-3 gap-[2px]">
                  {Array.from({ length: 9 }, (_, i) => (
                    <span key={i} className={`size-1 rounded-[1px] ${i % 2 ? 'bg-white/0' : 'bg-white/60'}`} />
                  ))}
                </div>
              }
              value="دریافت نسخه"
              label="با کد رهگیری"
            />
          </div>
          <p className="text-xs font-light text-white/80">
            کانسپت غیررسمی، طراحی{' '}
            <a href="https://hamzeh.framer.ai/?utm_source=snapp-doctor-concept&utm_medium=referral" className="underline underline-offset-4 hover:text-white">
              حمزه
            </a>
          </p>
        </div>
      </main>
    </div>
  );
}
