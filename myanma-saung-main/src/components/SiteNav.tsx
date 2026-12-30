import { useEffect, useState } from 'react';
import { ArrowUpRight, AudioLines, Menu } from 'lucide-react';
import { useLocation } from 'react-router-dom';
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu';
import './site-nav.css';

const destinations = [
  { id: 'home', label: 'Home' },
  { id: 'workflow', label: 'Workflow' },
  { id: 'about', label: 'About' },
  { id: 'contact', label: 'Contact' },
];

const SiteNav = () => {
  const { pathname } = useLocation();
  const [active, setActive] = useState('home');
  const [hovered, setHovered] = useState<number | null>(null);
  const [focused, setFocused] = useState<number | null>(null);
  const onHome = pathname === '/';
  const onAnalyzer = pathname === '/analyzer';
  const current = onHome ? destinations.findIndex(({ id }) => active === id) : -1;
  const highlight = hovered ?? focused ?? current;

  useEffect(() => {
    if (!onHome) return;
    const targets = destinations.map(({ id }) => document.getElementById(id));
    const about = document.getElementById('about');
    const trackSection = () => {
      const atBottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
      const current = targets.filter((target) => target && target.getBoundingClientRect().top <= window.innerHeight * .35);
      // On tall screens About and Contact can share the same scroll position.
      const aboutAtTop = window.location.hash === '#about' && (about?.getBoundingClientRect().top ?? 0) > 0;
      setActive(atBottom && !aboutAtTop ? 'contact' : current[current.length - 1]?.id ?? 'home');
    };

    trackSection();
    window.addEventListener('scroll', trackSection, { passive: true });
    window.addEventListener('resize', trackSection);
    window.addEventListener('hashchange', trackSection);
    return () => {
      window.removeEventListener('scroll', trackSection);
      window.removeEventListener('resize', trackSection);
      window.removeEventListener('hashchange', trackSection);
    };
  }, [onHome]);

  const link = ({ id, label }: typeof destinations[number], index: number, mobile = false) => (
    <a
      key={id}
      href={`/#${id}`}
      aria-current={current === index ? 'location' : undefined}
      className={mobile ? 'site-menu-link' : 'site-section-link'}
      onPointerEnter={mobile ? undefined : event => {
        if (event.pointerType !== 'touch') setHovered(index);
      }}
      onFocus={mobile ? undefined : event => {
        if (event.currentTarget.matches(':focus-visible')) {
          setHovered(null);
          setFocused(index);
        }
      }}
      onBlur={mobile ? undefined : () => setFocused(null)}
    >
      {label}
    </a>
  );

  return (
    <header className="fixed inset-x-0 top-3 z-40 mx-auto w-[94%] max-w-[1360px] md:top-6 md:w-[90%]">
      <nav
        aria-label="Main"
        className="glass site-nav flex items-center justify-between gap-1 rounded-full py-2 pl-4 pr-2 min-[980px]:grid min-[980px]:grid-cols-[1fr_auto_1fr] max-[390px]:pl-2.5 max-[390px]:pr-1 md:py-3 md:pl-6 md:pr-3"
      >
        <a href="/#home" className="flex w-fit items-center gap-2 whitespace-nowrap rounded-full max-[390px]:gap-1.5">
          <img src="/harp.svg" width="40" height="40" alt="" className="size-8 max-[390px]:size-7 sm:size-10" />
          <span className="pt-1 font-display text-xl max-[390px]:text-lg font-semibold tracking-tight sm:text-2xl">Myanmar Harp</span>
        </a>

        <div
          className="relative isolate hidden w-[clamp(21rem,36vw,25rem)] auto-cols-fr grid-flow-col min-[980px]:grid"
          onPointerLeave={() => setHovered(null)}
          onPointerCancel={() => setHovered(null)}
        >
          <span
            aria-hidden="true"
            className="site-nav-glider"
            style={{
              width: `${100 / destinations.length}%`,
              transform: `translateX(${Math.max(0, highlight) * 100}%)`,
              opacity: highlight >= 0 ? 1 : 0,
            }}
          />
          {destinations.map((item, index) => link(item, index))}
        </div>

        <div className="flex items-center justify-self-end">
          <a
            className="button-primary h-10 gap-1.5 px-3.5 text-[13px] max-[390px]:px-3 sm:h-11 sm:gap-2 sm:px-5 sm:text-sm"
            href={onAnalyzer ? '#analyzer' : '/analyzer'}
            aria-current={onAnalyzer ? 'page' : undefined}
          >
            {onAnalyzer && <AudioLines className="max-[390px]:hidden" size={17} aria-hidden="true" />}
            <span>{!onAnalyzer && <span className="hidden lg:inline">Open </span>}Analyzer</span>
            {!onAnalyzer && <ArrowUpRight className="max-[390px]:hidden" size={17} aria-hidden="true" />}
          </a>
          <DropdownMenu modal={false}>
            <DropdownMenuTrigger asChild>
              <button type="button" aria-label="Navigation menu" className="grid size-10 place-items-center rounded-full hover:bg-white/50 min-[980px]:hidden">
                <Menu size={20} />
              </button>
            </DropdownMenuTrigger>
            <DropdownMenuContent align="end" sideOffset={16} className="glass-strong w-48 rounded-3xl p-2">
              {destinations.map((item, index) => (
                <DropdownMenuItem key={item.id} asChild>{link(item, index, true)}</DropdownMenuItem>
              ))}
            </DropdownMenuContent>
          </DropdownMenu>
        </div>
      </nav>
    </header>
  );
};

export default SiteNav;
