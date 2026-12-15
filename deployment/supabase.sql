begin;
create schema if not exists agri_private;
revoke all on schema agri_private from public,anon,authenticated;
create table agri_private.events(
 owner uuid references auth.users(id) on delete cascade,
 rid text check(rid ~ '^[a-f0-9]{32}$'),
 area text not null check(area ~ '^[1-9][0-9]{2}$'),
 kind text not null,plant text not null,finding text not null,
 fingerprint text not null check(fingerprint ~ '^[a-f0-9]{64}$'),
 ts timestamptz not null default now(),
 primary key(owner,rid),unique(area,fingerprint));
alter table agri_private.events enable row level security;
revoke all on agri_private.events from public,anon,authenticated;
create table agri_private.settings(id boolean primary key check(id),minimum int check(minimum>=3),days int check(days between 1 and 30));
insert into agri_private.settings values(true,3,7);
alter table agri_private.settings enable row level security;
revoke all on agri_private.settings from public,anon,authenticated;
create function public.submit_report(rid text,region text,kind text,plant text,finding text,digest text)
returns void language plpgsql security definer set search_path='' as $$
begin
 if auth.uid() is null or (kind||'|'||plant||' - '||finding) not in ('disease|Cotton - Bacterial Blight','disease|Cotton - Curl Virus','disease|Maize - Curvularia Leaf Spot','disease|Maize - Leaf Spot','disease|Maize - Maydis Leaf Blight','disease|Maize - Sorghum Downy Mildew','disease|Maize - Streak Virus','disease|Maize - Turcicum Leaf Blight','disease|Potato - Early Blight','disease|Potato - Late Blight','disease|Rice - Bacterial Leaf Blight','disease|Rice - Brown Spot','disease|Rice - False Smut','disease|Rice - Leaf Blast','disease|Rice - Leaf Sheath Blight','disease|Tomato - Leaf Blight','disease|Tomato - Septoria Leaf Spot','disease|Wheat - Brown Rust','disease|Wheat - Yellow Rust','pest|Maize - Aphids','pest|Maize - Fall Armyworm','pest|Rice - Leaf Folder','pest|Rice - Rice Skipper','pest|Rice - White Stem Borer','pest|Rice - Yellow Stem Borer') then raise exception 'Invalid report'; end if;
 perform pg_advisory_xact_lock(hashtext(auth.uid()::text));
 delete from agri_private.events where ts<now()-interval '30 days';
 if (select count(*) from agri_private.events where owner=auth.uid() and ts>now()-interval '24 hours')>=20 then raise exception 'Daily limit'; end if;
 insert into agri_private.events(owner,rid,area,kind,plant,finding,fingerprint)
 values(auth.uid(),$1,$2,$3,$4,$5,$6) on conflict do nothing;
end $$;
create function public.remove_report(rid text) returns void language sql security definer set search_path='' as $$
 delete from agri_private.events where owner=auth.uid() and rid=$1
$$;
create function public.forget_reports() returns void language sql security definer set search_path='' as $$
 delete from agri_private.events where owner=auth.uid()
$$;
create function public.regional_feed(region text) returns jsonb language sql stable security definer set search_path='' as $$
 select jsonb_build_object('area',$1,'minimum',s.minimum,'days',s.days,'alerts',coalesce((
 select jsonb_agg(to_jsonb(t)) from (
 select plant as crop,kind as mode,finding as label from agri_private.events
 where area=$1 and ts>=now()-make_interval(days=>s.days) and auth.uid() is not null
 group by plant,kind,finding having count(distinct owner)>=s.minimum
 ) t),'[]'::jsonb)) from agri_private.settings s
$$;
revoke execute on function public.submit_report(text,text,text,text,text,text), public.remove_report(text), public.forget_reports(), public.regional_feed(text) from public,anon;
grant execute on function public.submit_report(text,text,text,text,text,text), public.remove_report(text), public.forget_reports(), public.regional_feed(text) to authenticated;
commit;
