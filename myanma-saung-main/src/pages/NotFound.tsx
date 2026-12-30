import WorkspaceBackground from '@/components/WorkspaceBackground';
import SiteNav from '@/components/SiteNav';

const NotFound = () => (
  <>
    <WorkspaceBackground />
    <SiteNav />
    <main className="relative grid min-h-svh place-items-center px-4 pt-20">
      <div className="glass max-w-lg rounded-[2rem] px-10 py-12 text-center">
        <p className="text-sm font-semibold text-muted-foreground">404</p>
        <h1 className="mb-8 mt-4 font-display text-5xl tracking-tight">Page not found</h1>
        <a href="/" className="button-primary">Return home</a>
      </div>
    </main>
  </>
);

export default NotFound;
